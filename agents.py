#!/usr/bin/env python
"""
Agent Systems for Fashion Search AI
===================================

This module adds three agent capabilities using LangChain where available:
- Conversational Agent: General assistant that can call the Fashion search tool
- Data Analytics Agent: Pandas-based agent over the fashion CSV/DataFrame
- SQL Agent: Reasoning agent over an auto-generated SQLite database

All agents leverage OpenAI via LangChain when OPENAI_API_KEY is present.
When the key is not present, graceful fallbacks are used where possible.
"""

from __future__ import annotations

import os
import json
import sqlite3
import re
from typing import Any, Dict, Optional, List

import pandas as pd

# Optional LangChain imports with safe fallbacks
_LANGCHAIN_AVAILABLE = True
try:
    # Core LLM and tools
    from langchain.tools import Tool  # type: ignore
    from langchain.agents import initialize_agent, AgentType  # type: ignore

    # OpenAI provider for LangChain
    try:
        from langchain_openai import ChatOpenAI  # type: ignore
    except Exception:  # pragma: no cover
        # Older langchain versions
        from langchain.chat_models import ChatOpenAI  # type: ignore

    # Pandas agent
    try:
        from langchain_experimental.agents import (
            create_pandas_dataframe_agent,  # type: ignore
        )
    except Exception:  # pragma: no cover
        create_pandas_dataframe_agent = None  # type: ignore

    # SQL toolkit
    try:
        from langchain_community.utilities import SQLDatabase  # type: ignore
    except Exception:  # pragma: no cover
        SQLDatabase = None  # type: ignore

    try:
        # Preferred import path in newer LangChain versions
        from langchain_community.agent_toolkits.sql.base import (  # type: ignore
            create_sql_agent,
        )
    except Exception:  # pragma: no cover
        try:
            # Legacy core path
            from langchain.agents.agent_toolkits import (  # type: ignore
                create_sql_agent,
            )
        except Exception:  # pragma: no cover
            try:
                # Older community umbrella path
                from langchain_community.agent_toolkits import (  # type: ignore
                    create_sql_agent,
                )
            except Exception:  # pragma: no cover
                create_sql_agent = None  # type: ignore
except Exception:
    _LANGCHAIN_AVAILABLE = False
    Tool = None  # type: ignore
    initialize_agent = None  # type: ignore
    AgentType = None  # type: ignore
    ChatOpenAI = None  # type: ignore
    create_pandas_dataframe_agent = None  # type: ignore
    SQLDatabase = None  # type: ignore
    create_sql_agent = None  # type: ignore


class AgentSystem:
    """Container that exposes three agent types over the existing app data."""

    def __init__(
        self,
        fashion_ai: Any,
        csv_path: str,
        sqlite_db_path: str = "fashion.db",
    ) -> None:
        self.fashion_ai = fashion_ai
        self.csv_path = csv_path
        self.sqlite_db_path = sqlite_db_path

        # Prefer environment variable for availability
        self.use_openai = bool(os.getenv("OPENAI_API_KEY"))

        # Load DataFrame (reuse from FashionSearchAI when available)
        try:
            self.df: pd.DataFrame = (
                self.fashion_ai.fashion_data
                if hasattr(self.fashion_ai, "fashion_data") and self.fashion_ai.fashion_data is not None
                else pd.read_csv(self.csv_path)
            )
        except Exception:
            self.df = pd.DataFrame()

        # Prepare SQLite from CSV if needed
        self._ensure_sqlite_db()

        # Conversation memory per conversation_id
        self._conversations: Dict[str, List[Dict[str, str]]] = {}

        # Lazily created agents
        self._conv_agent = None
        self._analytics_agent_cache: Optional[Any] = None
        self._sql_agent_cache: Optional[Any] = None

    # ---------- Utilities ----------
    def _ensure_sqlite_db(self) -> None:
        """Create SQLite DB from CSV/DataFrame if it does not exist."""
        # If DB exists but table missing or empty, rebuild
        if os.path.exists(self.sqlite_db_path):
            try:
                with sqlite3.connect(self.sqlite_db_path) as conn:
                    cur = conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='products'")
                    row = cur.fetchone()
                    if row:
                        cur = conn.execute("SELECT COUNT(*) FROM products")
                        count = cur.fetchone()[0]
                        if count and count > 0:
                            return  # Table exists with data
            except Exception:
                # Fall through to rebuild
                pass

        if self.df.empty:
            # Nothing we can do
            return

        # Normalize column names to simple identifiers for SQL
        normalized_df = self.df.copy()
        # Drop nested/dict columns that SQLite can't store directly
        if 'metadata' in normalized_df.columns:
            try:
                normalized_df = normalized_df.drop(columns=['metadata'])
            except Exception:
                pass
        normalized_df.columns = [
            str(c)
            .strip()
            .replace(" ", "_")
            .replace("-", "_")
            .replace("/", "_")
            for c in normalized_df.columns
        ]

        try:
            with sqlite3.connect(self.sqlite_db_path) as conn:
                normalized_df.to_sql("products", conn, index=False, if_exists="replace")
        except Exception:
            # Best-effort; the SQL agent will report unavailability if DB missing
            pass

    def _build_llm(self):
        """Return a ChatOpenAI LLM if OpenAI is available; else None."""
        if not _LANGCHAIN_AVAILABLE:
            return None
        if not self.use_openai:
            return None
        try:
            # Default to a fast, inexpensive model
            return ChatOpenAI(model="gpt-3.5-turbo", temperature=0)
        except Exception:
            return None

    # ---------- Tools ----------
    def _fashion_search_tool(self):
        """LangChain Tool wrapping the existing FashionSearch pipeline."""
        if not _LANGCHAIN_AVAILABLE:
            return None

        def _search(query: str) -> str:
            try:
                results = self.fashion_ai.run_complete_pipeline(query)
                top = []
                if (
                    results
                    and isinstance(results, dict)
                    and "reranked_results" in results
                    and getattr(results["reranked_results"], "empty", True) is False
                ):
                    df = results["reranked_results"].head(3)
                    for _, row in df.iterrows():
                        md = row["Metadatas"]
                        top.append(
                            {
                                "id": row["IDs"],
                                "name": md.get("Name", "N/A"),
                                "brand": md.get("Brand", "N/A"),
                                "price_inr": md.get("Price_INR", "N/A"),
                                "desc": str(row["Documents"])[:180],
                            }
                        )
                payload = {
                    "query": query,
                    "top": top,
                    "generated": results.get("generated_response", ""),
                }
                return json.dumps(payload)
            except Exception as e:
                return json.dumps({"error": f"search failed: {e}"})

        try:
            return Tool(
                name="fashion_search",
                func=_search,
                description=(
                    "Use this to search for fashion products. "
                    "Input should be a plain English search query. "
                    "Returns JSON containing top products and a generated explanation."
                ),
            )
        except Exception:
            return None

    # ---------- Agents ----------
    def get_conversational_agent(self):
        """Build (or return cached) conversational agent with search tool."""
        if self._conv_agent is not None:
            return self._conv_agent

        if not _LANGCHAIN_AVAILABLE:
            self._conv_agent = None
            return None

        llm = self._build_llm()
        if llm is None:
            self._conv_agent = None
            return None

        search_tool = self._fashion_search_tool()
        tools = [t for t in [search_tool] if t is not None]

        try:
            agent = initialize_agent(
                tools=tools,
                llm=llm,
                agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
                verbose=False,
                handle_parsing_errors=True,
            )
        except Exception:
            agent = None

        self._conv_agent = agent
        return self._conv_agent

    def converse(
        self,
        message: str,
        conversation_id: str = "default",
    ) -> Dict[str, Any]:
        """Run a conversational turn. Uses LangChain agent when available.

        Returns a dict with keys: reply, used_openai, used_tools, products
        """
        agent = self.get_conversational_agent()
        if agent is None:
            # Fallback: directly run fashion search and stitch a reply
            try:
                results = self.fashion_ai.run_complete_pipeline(message)
                reply = results.get("generated_response") or "I ran a search based on your request."
                products = self._results_to_products(results.get("reranked_results"))
                return {"reply": reply, "used_openai": False, "used_tools": ["fashion_search"], "products": products}
            except Exception:
                return {"reply": "Conversation agent unavailable (no OpenAI key).", "used_openai": False, "used_tools": [], "products": []}

        try:
            response = agent.run(message)  # type: ignore
            # Also fetch structured top products to display alongside the reply
            products: List[Dict[str, Any]] = []
            try:
                results = self.fashion_ai.run_complete_pipeline(message)
                products = self._results_to_products(results.get("reranked_results"))
            except Exception:
                products = []
            return {"reply": response, "used_openai": True, "used_tools": ["fashion_search"], "products": products}
        except Exception as e:
            return {"reply": f"Agent error: {e}", "used_openai": self.use_openai, "used_tools": [], "products": []}

    def analytics(self, question: str) -> Dict[str, Any]:
        """Answer analytics questions over the CSV using a Pandas agent."""
        # Default to SAFE curated analytics (no code exec)
        return self.analytics_safe(question)

    def analytics_safe(self, question: str) -> Dict[str, Any]:
        """Curated analytics without executing arbitrary code.

        Supports:
        - average price per brand
        - count of products per brand
        - average rating per brand
        - top N cheapest/expensive products
        - price summary statistics
        """
        if self.df.empty:
            return {"answer": "Dataset not loaded.", "used_openai": False}

        import numpy as np
        df = self.df.copy()
        # Normalize common columns
        for col in ["price", "avg_rating", "brand", "name", "p_id"]:
            if col not in df.columns and col.capitalize() in df.columns:
                df[col] = df[col.capitalize()]

        # Ensure numeric types
        if "price" in df.columns:
            df["price"] = pd.to_numeric(df["price"], errors="coerce")
        if "avg_rating" in df.columns:
            df["avg_rating"] = pd.to_numeric(df["avg_rating"], errors="coerce")

        q = (question or "").lower()
        lines: List[str] = []

        def fmt_currency(x: float) -> str:
            try:
                return f"₹{int(round(x)):,}"
            except Exception:
                return str(x)

        try:
            if "average price" in q and "brand" in q:
                if "brand" not in df.columns or "price" not in df.columns:
                    return {"answer": "Required columns 'brand' and 'price' not found.", "used_openai": False}
                s = (
                    df.dropna(subset=["brand", "price"]).groupby("brand")["price"].mean().sort_values(ascending=False)
                )
                lines.append("Average price per brand:")
                for brand, val in s.head(50).items():
                    lines.append(f"- {brand}: {fmt_currency(val)}")
            elif ("count" in q or "how many" in q) and "brand" in q:
                if "brand" not in df.columns:
                    return {"answer": "Required column 'brand' not found.", "used_openai": False}
                s = df.dropna(subset=["brand"]).groupby("brand").size().sort_values(ascending=False)
                lines.append("Number of products per brand:")
                for brand, val in s.head(50).items():
                    lines.append(f"- {brand}: {int(val)}")
            elif ("average" in q or "avg" in q) and ("rating" in q):
                if "brand" not in df.columns or "avg_rating" not in df.columns:
                    return {"answer": "Required columns 'brand' and 'avg_rating' not found.", "used_openai": False}
                s = (
                    df.dropna(subset=["brand", "avg_rating"]).groupby("brand")["avg_rating"].mean().sort_values(ascending=False)
                )
                lines.append("Average rating per brand:")
                for brand, val in s.head(50).items():
                    lines.append(f"- {brand}: {round(float(val), 2)}")
            elif ("top" in q or "cheapest" in q or "expensive" in q) and "price" in q:
                if "price" not in df.columns:
                    return {"answer": "Required column 'price' not found.", "used_openai": False}
                n = 5
                m = __import__("re").search(r"top\s+(\d+)", q)
                if m:
                    n = int(m.group(1))
                candidates = df.dropna(subset=["price"]).copy()
                if "cheapest" in q or "low" in q:
                    candidates = candidates.sort_values("price", ascending=True)
                    title = f"Top {n} cheapest products:"
                else:
                    candidates = candidates.sort_values("price", ascending=False)
                    title = f"Top {n} most expensive products:"
                lines.append(title)
                for _, r in candidates.head(n).iterrows():
                    name = str(r.get("name", ""))
                    price = fmt_currency(float(r.get("price", np.nan)))
                    brand = str(r.get("brand", ""))
                    pid = r.get("p_id", "")
                    lines.append(f"- {name} — {brand} — {price} (id: {pid})")
            elif "summary" in q or "describe" in q or "stats" in q:
                if "price" not in df.columns:
                    return {"answer": "Required column 'price' not found.", "used_openai": False}
                desc = df["price"].describe()
                lines.append("Price summary statistics:")
                lines.append(f"- count: {int(desc['count'])}")
                lines.append(f"- mean: {fmt_currency(float(desc['mean']))}")
                lines.append(f"- min: {fmt_currency(float(desc['min']))}")
                lines.append(f"- 25%: {fmt_currency(float(desc['25%']))}")
                lines.append(f"- 50%: {fmt_currency(float(desc['50%']))}")
                lines.append(f"- 75%: {fmt_currency(float(desc['75%']))}")
                lines.append(f"- max: {fmt_currency(float(desc['max']))}")
            else:
                lines.append("Supported analytics (safe mode):")
                lines.append("- Average price per brand")
                lines.append("- Count of products per brand")
                lines.append("- Average rating per brand")
                lines.append("- Top N cheapest/most expensive products")
                lines.append("- Price summary statistics")

            return {"answer": "\n".join(lines), "used_openai": False}
        except Exception as e:
            return {"answer": f"Analytics error (safe): {e}", "used_openai": False}

    def sql_query(self, question: str) -> Dict[str, Any]:
        """Answer questions over SQLite using a SQL agent."""
        if not _LANGCHAIN_AVAILABLE or SQLDatabase is None or create_sql_agent is None:
            return {"answer": "SQL agent unavailable. Please install LangChain packages.", "used_openai": False}

        if not os.path.exists(self.sqlite_db_path):
            return {"answer": "SQLite database not found.", "used_openai": False}

        llm = self._build_llm()
        if llm is None:
            return {"answer": "SQL agent requires OPENAI_API_KEY.", "used_openai": False}

        try:
            db = SQLDatabase.from_uri(f"sqlite:///{self.sqlite_db_path}")
            agent = self._sql_agent_cache
            if agent is None:
                agent = create_sql_agent(
                    llm=llm,
                    db=db,
                    verbose=False,
                    handle_parsing_errors=True,
                )
                self._sql_agent_cache = agent
            answer = agent.run(question)  # type: ignore
            return {"answer": str(answer), "used_openai": True}
        except Exception as e:
            return {"answer": f"SQL agent error: {e}", "used_openai": self.use_openai}

    def _results_to_products(self, df: Any, limit: int = 3) -> List[Dict[str, Any]]:
        """Convert reranked_results DataFrame into a list of product dicts suitable for UI rendering."""
        products: List[Dict[str, Any]] = []
        try:
            if df is None or getattr(df, "empty", True):
                return products
            for _, row in df.head(limit).iterrows():
                md = row.get("Metadatas", {}) if isinstance(row, dict) else row["Metadatas"]
                pid = row.get("IDs") if isinstance(row, dict) else row["IDs"]
                doc = row.get("Documents") if isinstance(row, dict) else row["Documents"]
                products.append(
                    {
                        "IDs": pid,
                        "Documents": doc,
                        "Metadatas": md,
                        "image": f"/api/image/{pid}",
                    }
                )
        except Exception:
            return []
        return products

    def sql_products(self, question: str, limit: int = 5) -> Dict[str, Any]:
        """Generate a SQL query with LLM and return structured product rows.

        Returns keys: products (list), sql (str), used_openai (bool), error (optional)
        """
        if not os.path.exists(self.sqlite_db_path):
            return {"products": [], "sql": None, "used_openai": False, "error": "SQLite database not found."}

        llm = self._build_llm()
        if llm is None:
            return {"products": [], "sql": None, "used_openai": False, "error": "OPENAI_API_KEY required for SQL products mode."}

        # Try to get schema to guide the model
        schema_text = ""
        try:
            if SQLDatabase is not None:
                db = SQLDatabase.from_uri(f"sqlite:///{self.sqlite_db_path}")
                schema_text = db.get_table_info()
        except Exception:
            schema_text = ""

        # 1) Rule-based SQL builder first (deterministic and safe)
        rule_sql = self._build_rule_based_sql(question, limit)
        try:
            with sqlite3.connect(self.sqlite_db_path) as conn:
                conn.row_factory = sqlite3.Row
                rows = conn.execute(rule_sql).fetchall()
            if rows:
                return self._rows_to_products(rows, rule_sql, used_openai=False)
        except Exception:
            pass

        prompt = (
            "You are an expert SQLite query generator. Based on the user's request, "
            "output ONLY one SQLite SELECT statement for table 'products'. "
            "Return columns if present: p_id, name, brand, price, avg_rating, description, colour, products. "
            f"Limit the rows to {limit}. Do not wrap in markdown, do not add explanations.\n\n"
            f"SCHEMA:\n{schema_text}\n\n"
            f"USER REQUEST:\n{question}\n"
        )

        try:
            response = llm.invoke(prompt)  # type: ignore
            raw_text = getattr(response, "content", None) or str(response)

            # Extract first SELECT ... statement
            code = raw_text
            m = re.search(r"```sql\s*(.*?)```", raw_text, flags=re.IGNORECASE | re.DOTALL)
            if m:
                code = m.group(1)
            m2 = re.search(r"(?is)(select\s+.*?)(?:;|$)", code)
            if m2:
                code = m2.group(1)
            code = code.strip()
            code = self._sanitize_llm_sql(code)
            
            def _default_sql(max_rows: int) -> str:
                return (
                    "SELECT p_id, name, brand, price, avg_rating, description, colour, products "
                    "FROM products "
                    "WHERE p_id IS NOT NULL "
                    "ORDER BY avg_rating DESC "
                    f"LIMIT {max_rows}"
                )

            if not code.lower().startswith("select"):
                code = _default_sql(limit)
            else:
                # Append LIMIT if missing
                if " limit " not in f" {code.lower()} ":
                    code = f"{code} LIMIT {limit}"

            try:
                with sqlite3.connect(self.sqlite_db_path) as conn:
                    conn.row_factory = sqlite3.Row
                    cursor = conn.execute(code)
                    rows = cursor.fetchall()
            except Exception:
                # 2) Fall back to rule-based SQL
                try:
                    with sqlite3.connect(self.sqlite_db_path) as conn:
                        conn.row_factory = sqlite3.Row
                        rows = conn.execute(rule_sql).fetchall()
                    code = rule_sql
                except Exception:
                    # 3) Final fallback to generic default SQL
                    fallback_sql = _default_sql(limit)
                    with sqlite3.connect(self.sqlite_db_path) as conn:
                        conn.row_factory = sqlite3.Row
                        cursor = conn.execute(fallback_sql)
                        rows = cursor.fetchall()
                    code = fallback_sql

            return self._rows_to_products(rows, code, used_openai=True)
        except Exception as e:
            return {"products": [], "sql": None, "used_openai": self.use_openai, "error": f"SQL products error: {e}"}

    def _rows_to_products(self, rows: List[sqlite3.Row], sql: str, used_openai: bool) -> Dict[str, Any]:
        products: List[Dict[str, Any]] = []
        for row in rows:
            row_dict = dict(row)
            product_id = (
                row_dict.get("p_id")
                or row_dict.get("Product_id")
                or row_dict.get("id")
            )
            products.append(
                {
                    "IDs": product_id,
                    "Documents": row_dict.get("description") or row_dict.get("Description") or "",
                    "Metadatas": {
                        "Name": row_dict.get("name") or row_dict.get("Name"),
                        "Brand": row_dict.get("brand") or row_dict.get("Brand"),
                        "Price_INR": row_dict.get("price") or row_dict.get("Price_INR"),
                        "Colour": row_dict.get("colour") or row_dict.get("Colour"),
                        "Rating": row_dict.get("avg_rating") or row_dict.get("Rating"),
                        "Product_type": row_dict.get("products") or row_dict.get("Product_type"),
                    },
                    "image": f"/api/image/{product_id}" if product_id else None,
                    "row": row_dict,
                }
            )

        return {"products": products, "sql": sql, "used_openai": used_openai}

    def _build_rule_based_sql(self, question: str, limit: int) -> str:
        text = (question or "").lower()
        # price range and upper bound
        price_min = None
        price_max = None
        # e.g., "between 1500 and 3000", "from 1500 to 3000"
        m = re.search(r"(?:between|from)\s*₹?\s*(\d{3,6})\s*(?:and|to|-)\s*₹?\s*(\d{3,6})", text)
        if m:
            try:
                a = int(m.group(1))
                b = int(m.group(2))
                price_min, price_max = (min(a,b), max(a,b))
            except Exception:
                price_min = price_min or None
                price_max = price_max or None
        m = re.search(r"(?:under|below|less than|<|<=|upto|up to)\s*₹?\s*(\d{3,6})", text)
        if not m:
            m = re.search(r"price\s*[<≤]\s*₹?\s*(\d{3,6})", text)
        if m:
            try:
                price_max = int(m.group(1))
            except Exception:
                price_max = None

        # top N
        top_n = limit
        m = re.search(r"top\s+(\d+)", text)
        if m:
            try:
                top_n = int(m.group(1))
            except Exception:
                top_n = limit
        # also catch patterns like "cheapest 10", "lowest 7", "first 8"
        if top_n == limit:
            m = re.search(r"(?:cheapest|lowest|first)\s+(\d+)", text)
            if m:
                try:
                    top_n = int(m.group(1))
                except Exception:
                    top_n = limit

        # rating threshold
        rating_min = None
        m = re.search(r"rating\s*[>=]\s*(\d(?:\.\d)?)", text)
        if not m:
            m = re.search(r"(\d(?:\.\d)?)\s*\+\s*rating", text)
        if m:
            try:
                rating_min = float(m.group(1))
            except Exception:
                rating_min = None

        # order by
        order = "avg_rating DESC"
        if any(w in text for w in ["cheap", "cheapest", "low to high", "price asc", "price low"]):
            order = "price ASC"
        if any(w in text for w in ["expensive", "high to low", "price desc", "price high"]):
            order = "price DESC"
        if "rating" in text and "desc" in text:
            order = "avg_rating DESC"
        if "rating" in text and "asc" in text:
            order = "avg_rating ASC"

        # color(s)
        colors = [
            "black","white","red","blue","green","pink","yellow","orange","maroon","navy",
            "sea green","purple","violet","grey","gray","beige","brown","peach","gold","golden","silver","multi"
        ]
        color_term = None
        for c in colors:
            if c in text:
                color_term = c
                break

        # brand
        brand_term = None
        # patterns: "from anouk", "by anouk", "brand anouk"
        m = re.search(r"\bfrom\s+([a-z0-9&' .-]{2,})\b", text)
        if not m:
            m = re.search(r"\bby\s+([a-z0-9&' .-]{2,})\b", text)
        if not m:
            m = re.search(r"\bbrand\s+([a-z0-9&' .-]{2,})\b", text)
        if m:
            brand_term = m.group(1).strip()
            # discard false positives like 'price', 'rating', 'colour', 'color'
            reserved = {"price","rating","colour","color","colors","type","products","asc","desc"}
            if brand_term in reserved:
                brand_term = None

        # product types
        types = []
        if "kurta set" in text or "kurta sets" in text:
            types.append("kurta set")
        if "kurta" in text:
            types.append("kurta")
        if not types:
            # generic heuristics
            for t in ["saree","dress","jacket","shirt","jeans","lehenga","skirt","top","t-shirt","tshirt"]:
                if t in text:
                    types.append(t)

        # Build WHERE clauses
        where = ["p_id IS NOT NULL"]
        if price_min is not None:
            where.append(f"price >= {price_min}")
        if price_max is not None:
            where.append(f"price <= {price_max}")
        if rating_min is not None:
            where.append(f"avg_rating >= {rating_min}")
        if color_term is not None:
            esc = color_term.replace("'", "''")
            where.append(f"LOWER(colour) LIKE '%{esc}%' ")
        if brand_term is not None:
            esc = brand_term.replace("'", "''").strip()
            # if brand phrase contains extra words (e.g., endings), keep first token
            esc = esc.split()[0]
            where.append(f"LOWER(brand) LIKE '%{esc}%' ")
        if types:
            ors = []
            for t in types:
                esc = t.replace("'", "''")
                ors.append(f"LOWER(products) LIKE '%{esc}%' ")
            where.append("(" + " OR ".join(ors) + ")")

        where_sql = " AND ".join(where) if where else "1=1"
        sql = (
            "SELECT p_id, name, brand, price, avg_rating, description, colour, products "
            "FROM products "
            f"WHERE {where_sql} "
            f"ORDER BY {order} "
            f"LIMIT {top_n}"
        )
        return sql

    def _sanitize_llm_sql(self, sql: str) -> str:
        """Remove obvious hallucinated brand filters like LOWER(brand) LIKE '%price%' and similar."""
        if not sql:
            return sql
        s = sql
        # Remove brand LIKE reserved tokens
        reserved = [
            "price", "priced", "rating", "colour", "color", "colors",
            "type", "products", "between", "and", "to", "from", "asc", "desc"
        ]
        for tok in reserved:
            pattern = re.compile(rf"\s+AND\s+LOWER\(\s*brand\s*\)\s+LIKE\s*'%\s*{re.escape(tok)}\s*%'", re.IGNORECASE)
            s = pattern.sub("", s)
        # Normalize spacing
        s = re.sub(r"\s+", " ", s).strip()
        return s


