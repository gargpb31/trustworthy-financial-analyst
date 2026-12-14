"""sqlglot AST static analyzer, Schema-Ontology KG validator, and LIMIT rewriter."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError
from sqlglot.optimizer.scope import Scope, build_scope

from tfa.kg.retriever import SchemaOntologyRetriever
from tfa.sandbox.policies import SandboxPolicy


DISALLOWED_AST_NODES: tuple[type[exp.Expression], ...] = (
    exp.Insert,
    exp.Update,
    exp.Delete,
    exp.Drop,
    exp.Create,
    exp.Alter,
    exp.Merge,
    exp.Command,
    exp.Pragma,
    exp.Copy,
    exp.Attach,
    exp.Detach,
    exp.Use,
    exp.Set,
    exp.Transaction,
    exp.Commit,
    exp.Rollback,
    exp.Execute,
    exp.Describe,
    exp.Cache,
    exp.Uncache,
    exp.LoadData,
    exp.Grant,
    exp.Revoke,
)

# Some sqlglot versions expose TruncateTable vs Truncate
for _optional_node_name in ("TruncateTable", "Truncate", "Analyze", "Explain", "Kill"):
    _cls = getattr(exp, _optional_node_name, None)
    if _cls is not None and isinstance(_cls, type):
        DISALLOWED_AST_NODES = DISALLOWED_AST_NODES + (_cls,)

ALLOWED_ROOT_NODES: tuple[type[exp.Expression], ...] = (
    exp.Select,
    exp.Union,
    exp.Intersect,
    exp.Except,
)


@dataclass(frozen=True)
class ValidationIssue:
    """Single security, schema, or governance finding from AST inspection."""

    code: str
    message: str
    severity: str = "ERROR"  # "ERROR" or "WARNING"


@dataclass(frozen=True)
class SandboxValidationResult:
    """Full structured output from SQLASTValidator."""

    is_safe: bool
    original_sql: str
    normalized_sql: str | None
    referenced_tables: list[str] = field(default_factory=list)
    referenced_columns: list[str] = field(default_factory=list)
    violations: list[ValidationIssue] = field(default_factory=list)
    warnings: list[ValidationIssue] = field(default_factory=list)
    applied_limit: int | None = None

    @property
    def error_messages(self) -> list[str]:
        return [f"[{v.code}] {v.message}" for v in self.violations]


class SQLASTValidator:
    """Verifies SQL queries strictly via sqlglot AST traversal and KG schema grounding."""

    def __init__(
        self,
        kg_retriever: SchemaOntologyRetriever,
        policy: SandboxPolicy | None = None,
    ) -> None:
        self.kg_retriever = kg_retriever
        self.policy = policy or SandboxPolicy()
        self._known_tables: dict[str, dict[str, dict]] = {
            t.lower(): self.kg_retriever.get_table_columns(t)
            for t in self.kg_retriever.list_tables()
        }
        self._pii_columns: set[tuple[str, str]] = self.kg_retriever.get_pii_columns()

    def validate(self, sql: str) -> SandboxValidationResult:
        """Parse, verify, and safely normalize an analyst SQL query."""
        if not sql or not sql.strip():
            return SandboxValidationResult(
                is_safe=False,
                original_sql=sql,
                normalized_sql=None,
                violations=[ValidationIssue("EMPTY_SQL", "SQL query cannot be empty.")],
            )

        try:
            trees = sqlglot.parse(sql, read=self.policy.dialect)
        except ParseError as exc:
            return SandboxValidationResult(
                is_safe=False,
                original_sql=sql,
                normalized_sql=None,
                violations=[ValidationIssue("SQL_PARSE_ERROR", f"Failed to parse SQL: {exc}")],
            )

        non_null_trees = [t for t in trees if t is not None]
        if len(non_null_trees) != 1:
            return SandboxValidationResult(
                is_safe=False,
                original_sql=sql,
                normalized_sql=None,
                violations=[
                    ValidationIssue(
                        "MULTI_STATEMENT",
                        f"Exactly one SQL statement is allowed; found {len(non_null_trees)}.",
                    )
                ],
            )

        tree = non_null_trees[0]
        violations: list[ValidationIssue] = []
        warnings: list[ValidationIssue] = []

        # 1. Statement type allowlist & disallowed AST node scan
        if not isinstance(tree, ALLOWED_ROOT_NODES):
            violations.append(
                ValidationIssue(
                    "DISALLOWED_STATEMENT",
                    f"Only read-only SELECT/SET-OP/CTE queries are permitted; got {type(tree).__name__}.",
                )
            )
            return SandboxValidationResult(
                is_safe=False,
                original_sql=sql,
                normalized_sql=None,
                violations=violations,
            )

        for node in tree.walk():
            if isinstance(node, DISALLOWED_AST_NODES):
                violations.append(
                    ValidationIssue(
                        "DISALLOWED_AST_NODE",
                        f"Forbidden SQL operation detected in AST: {type(node).__name__}.",
                    )
                )

        # 2. Complexity guardrails (joins, CTEs, subquery nesting)
        join_count = sum(1 for _ in tree.find_all(exp.Join))
        if join_count > self.policy.max_joins:
            violations.append(
                ValidationIssue(
                    "MAX_JOINS_EXCEEDED",
                    f"Query uses {join_count} JOINs, exceeding max_joins={self.policy.max_joins}.",
                )
            )

        cte_count = sum(1 for _ in tree.find_all(exp.CTE))
        if cte_count > self.policy.max_ctes:
            violations.append(
                ValidationIssue(
                    "MAX_CTES_EXCEEDED",
                    f"Query uses {cte_count} CTEs, exceeding max_ctes={self.policy.max_ctes}.",
                )
            )

        subquery_depth = self._compute_subquery_depth(tree)
        if subquery_depth > self.policy.max_subquery_depth:
            violations.append(
                ValidationIssue(
                    "MAX_SUBQUERY_DEPTH_EXCEEDED",
                    f"Subquery depth {subquery_depth} exceeds max_subquery_depth={self.policy.max_subquery_depth}.",
                )
            )

        # 3. Dangerous function scan
        for fn_node in tree.find_all((exp.Func, exp.Anonymous)):
            fn_name = self._extract_function_name(fn_node)
            if fn_name in self.policy.blocked_functions:
                violations.append(
                    ValidationIssue(
                        "BLOCKED_FUNCTION",
                        f"Function '{fn_name}' is blocked by sandbox security policy.",
                    )
                )

        # 4. System schema / table prefix check on all Table nodes
        for tbl_node in tree.find_all(exp.Table):
            db_name = (tbl_node.db or "").lower()
            cat_name = (tbl_node.catalog or "").lower()
            tbl_name = (tbl_node.name or "").lower()
            if db_name in self.policy.blocked_schemas or cat_name in self.policy.blocked_schemas:
                violations.append(
                    ValidationIssue(
                        "BLOCKED_SYSTEM_SCHEMA",
                        f"Access to system schema '{cat_name or db_name}' is forbidden.",
                    )
                )
            if any(tbl_name.startswith(prefix) for prefix in self.policy.blocked_table_prefixes):
                violations.append(
                    ValidationIssue(
                        "BLOCKED_SYSTEM_TABLE",
                        f"Access to internal system table '{tbl_name}' is forbidden.",
                    )
                )

        # 5. Scope-aware Schema, PII, SELECT *, and Join validation
        ref_tables: set[str] = set()
        ref_columns: set[str] = set()
        try:
            root_scope = build_scope(tree)
        except Exception as exc:
            violations.append(
                ValidationIssue("SCOPE_ANALYSIS_ERROR", f"Unable to resolve query scope: {exc}")
            )
            root_scope = None

        if root_scope is not None:
            self._validate_scopes(
                root_scope=root_scope,
                ref_tables=ref_tables,
                ref_columns=ref_columns,
                violations=violations,
                warnings=warnings,
            )

        # 6. Enforce or clamp outermost LIMIT
        applied_limit = None
        if not violations:
            applied_limit = self._enforce_limit(tree, warnings)
            normalized_sql = tree.sql(dialect=self.policy.dialect)
        else:
            normalized_sql = None

        return SandboxValidationResult(
            is_safe=len(violations) == 0,
            original_sql=sql,
            normalized_sql=normalized_sql,
            referenced_tables=sorted(ref_tables),
            referenced_columns=sorted(ref_columns),
            violations=violations,
            warnings=warnings,
            applied_limit=applied_limit,
        )

    def _extract_function_name(self, node: exp.Expression) -> str:
        if isinstance(node, exp.Anonymous):
            return (node.name or "").lower()
        sql_name = getattr(node, "sql_name", None)
        if callable(sql_name):
            return str(sql_name()).lower()
        return str(node.key or "").lower()

    def _compute_subquery_depth(self, node: exp.Expression, depth: int = 0) -> int:
        max_depth = depth
        for child in node.iter_expressions():
            next_depth = depth + 1 if isinstance(child, exp.Subquery) else depth
            max_depth = max(max_depth, self._compute_subquery_depth(child, next_depth))
        return max_depth

    def _resolve_source_in_hierarchy(self, scope: Scope, qualifier: str) -> Any:
        curr: Scope | None = scope
        q_low = qualifier.lower()
        while curr is not None:
            for src_key, src_val in curr.sources.items():
                if src_key.lower() == q_low:
                    return src_val
            curr = curr.parent
        return None

    def _collect_physical_tables_in_scope(self, scope: Scope) -> list[str]:
        tables: list[str] = []
        for src_val in scope.sources.values():
            if isinstance(src_val, exp.Table):
                tables.append(src_val.name.lower())
        return tables

    def _get_scope_exposed_columns(self, source_scope: Scope) -> set[str] | None:
        """Return lowercase exposed output column names of a CTE/subquery scope, or None if `*`."""
        expr = source_scope.expression
        if isinstance(expr, exp.Union):
            # Take left branch output columns
            left = expr.left
            if isinstance(left, exp.Select):
                names = set()
                for sel in left.expressions:
                    if isinstance(sel, exp.Star) or (isinstance(sel, exp.Column) and isinstance(sel.this, exp.Star)):
                        return None
                    names.add(sel.alias_or_name.lower())
                return names
            return None
        if isinstance(expr, exp.Select):
            names: set[str] = set()
            for sel in expr.expressions:
                if isinstance(sel, exp.Star) or (isinstance(sel, exp.Column) and isinstance(sel.this, exp.Star)):
                    return None
                if sel.alias_or_name:
                    names.add(sel.alias_or_name.lower())
            return names
        return None

    def _validate_scopes(
        self,
        root_scope: Scope,
        ref_tables: set[str],
        ref_columns: set[str],
        violations: list[ValidationIssue],
        warnings: list[ValidationIssue],
    ) -> None:
        for scope in root_scope.traverse():
            # A. Validate all physical table references in this scope
            physical_tables: dict[str, str] = {}  # alias/key -> physical_table_lower
            for alias_key, src_val in scope.sources.items():
                if isinstance(src_val, exp.Table):
                    tbl_low = src_val.name.lower()
                    db_part = (src_val.db or "").lower()
                    cat_part = (src_val.catalog or "").lower()
                    if cat_part or (db_part and db_part != "main"):
                        violations.append(
                            ValidationIssue(
                                "DISALLOWED_SCHEMA_QUALIFIER",
                                f"Cross-database/schema qualifier '{cat_part or db_part}.{tbl_low}' is not permitted.",
                            )
                        )
                        continue
                    if self.policy.require_known_schema and tbl_low not in self._known_tables:
                        violations.append(
                            ValidationIssue(
                                "UNKNOWN_TABLE",
                                f"Table '{src_val.name}' does not exist in the FSI Schema-Ontology KG.",
                            )
                        )
                        continue
                    ref_tables.add(tbl_low)
                    physical_tables[alias_key.lower()] = tbl_low

            # B. Check SELECT * / t.*
            if isinstance(scope.expression, exp.Select):
                for sel_expr in scope.expression.expressions:
                    is_bare_star = isinstance(sel_expr, exp.Star)
                    is_qual_star = isinstance(sel_expr, exp.Column) and isinstance(sel_expr.this, exp.Star)
                    if is_bare_star or is_qual_star:
                        if self.policy.block_select_star:
                            violations.append(
                                ValidationIssue(
                                    "BLOCKED_SELECT_STAR",
                                    "SELECT * is disallowed by policy; explicitly list projected columns.",
                                )
                            )
                        elif self.policy.block_pii_columns:
                            # If SELECT * touches a table with restricted PII, block it!
                            if is_qual_star:
                                q = sel_expr.table.lower()
                                target_tbl = physical_tables.get(q)
                                candidate_tbls = [target_tbl] if target_tbl else []
                            else:
                                candidate_tbls = list(set(physical_tables.values()))
                            for cand in candidate_tbls:
                                if cand and any(t == cand for (t, _) in self._pii_columns):
                                    violations.append(
                                        ValidationIssue(
                                            "PII_EXPOSURE_VIA_STAR",
                                            f"SELECT * on '{cand}' would expose restricted PII columns.",
                                        )
                                    )

            # C. Validate column references & PII rules
            for col in scope.columns:
                if isinstance(col.this, exp.Star):
                    continue
                col_name = col.name.lower()
                if not col_name:
                    continue
                qualifier = col.table.lower() if col.table else ""

                if qualifier:
                    resolved = self._resolve_source_in_hierarchy(scope, qualifier)
                    if resolved is None:
                        violations.append(
                            ValidationIssue(
                                "UNKNOWN_TABLE_ALIAS",
                                f"Qualifier '{col.table}' in '{col.sql()}' does not match any table or CTE in scope.",
                            )
                        )
                        continue
                    if isinstance(resolved, exp.Table):
                        phys_tbl = resolved.name.lower()
                        self._check_physical_column(
                            phys_tbl, col_name, ref_columns, violations
                        )
                    elif isinstance(resolved, Scope):
                        exposed = self._get_scope_exposed_columns(resolved)
                        if exposed is not None and col_name not in exposed:
                            violations.append(
                                ValidationIssue(
                                    "UNKNOWN_CTE_COLUMN",
                                    f"Column '{col.name}' is not exposed by subquery/CTE '{col.table}'.",
                                )
                            )
                else:
                    # Unqualified column: check physical tables + CTE/subquery sources in current scope
                    matched_phys: list[str] = []
                    matched_cte = False
                    for _, src_val in scope.sources.items():
                        if isinstance(src_val, exp.Table):
                            t_low = src_val.name.lower()
                            if t_low in self._known_tables and col_name in self._known_tables[t_low]:
                                matched_phys.append(t_low)
                        elif isinstance(src_val, Scope):
                            exposed = self._get_scope_exposed_columns(src_val)
                            if exposed is None or col_name in exposed:
                                matched_cte = True

                    # Also check parent scopes for correlated subqueries
                    if not matched_phys and not matched_cte and scope.parent is not None:
                        for parent_tbl in self._collect_physical_tables_in_scope(scope.parent):
                            if parent_tbl in self._known_tables and col_name in self._known_tables[parent_tbl]:
                                matched_phys.append(parent_tbl)

                    if matched_phys:
                        for tbl in matched_phys:
                            self._check_physical_column(tbl, col_name, ref_columns, violations)
                    elif not matched_cte and self.policy.require_known_schema:
                        # Allow SELECT alias references only in GROUP BY / HAVING / ORDER BY / QUALIFY
                        # when defined via an explicit `expr AS alias` in the SELECT projection.
                        select_aliases = (
                            {
                                sel.alias.lower()
                                for sel in scope.expression.expressions
                                if isinstance(sel, exp.Alias) and sel.alias
                            }
                            if isinstance(scope.expression, exp.Select)
                            else set()
                        )
                        in_post_select_clause = (
                            col.find_ancestor(exp.Group, exp.Having, exp.Order, exp.Qualify) is not None
                        )
                        if not (in_post_select_clause and col_name in select_aliases):
                            violations.append(
                                ValidationIssue(
                                    "UNKNOWN_COLUMN",
                                    f"Column '{col.name}' was not found in any table or CTE in scope.",
                                )
                            )

            # D. Validate JOINs against Schema-Ontology KG FKs
            if isinstance(scope.expression, exp.Select):
                self._validate_joins_in_scope(scope, violations, warnings)

    def _check_physical_column(
        self,
        table_name: str,
        col_name: str,
        ref_columns: set[str],
        violations: list[ValidationIssue],
    ) -> None:
        if table_name not in self._known_tables:
            return
        if self.policy.require_known_schema and col_name not in self._known_tables[table_name]:
            violations.append(
                ValidationIssue(
                    "UNKNOWN_COLUMN",
                    f"Column '{col_name}' does not exist on table '{table_name}'.",
                )
            )
            return
        ref_columns.add(f"{table_name}.{col_name}")
        if self.policy.block_pii_columns and (table_name, col_name) in self._pii_columns:
            violations.append(
                ValidationIssue(
                    "PII_COLUMN_BLOCKED",
                    f"Access to restricted PII column '{table_name}.{col_name}' is blocked by governance policy.",
                )
            )

    def _validate_joins_in_scope(
        self,
        scope: Scope,
        violations: list[ValidationIssue],
        warnings: list[ValidationIssue],
    ) -> None:
        assert isinstance(scope.expression, exp.Select)
        joins = scope.expression.args.get("joins") or []
        for join in joins:
            kind = (join.args.get("kind") or "").upper()
            on_expr = join.args.get("on")
            using_expr = join.args.get("using")
            if kind == "CROSS" or (on_expr is None and using_expr is None and kind != "NATURAL"):
                issue = ValidationIssue(
                    "CARTESIAN_JOIN",
                    f"Unconstrained/CROSS join detected on '{join.this.sql()}'.",
                    severity="ERROR" if self.policy.require_fk_joins else "WARNING",
                )
                (violations if self.policy.require_fk_joins else warnings).append(issue)
                continue

            if on_expr is not None:
                eq_nodes = list(on_expr.find_all(exp.EQ))
                verified_any_fk = False
                touches_only_physical = True
                for eq in eq_nodes:
                    left, right = eq.left, eq.right
                    if isinstance(left, exp.Column) and isinstance(right, exp.Column):
                        lt = self._resolve_source_in_hierarchy(scope, left.table) if left.table else None
                        rt = self._resolve_source_in_hierarchy(scope, right.table) if right.table else None
                        if isinstance(lt, exp.Table) and isinstance(rt, exp.Table):
                            if self.kg_retriever.is_valid_fk_join(lt.name, left.name, rt.name, right.name):
                                verified_any_fk = True
                        else:
                            touches_only_physical = False
                if touches_only_physical and eq_nodes and not verified_any_fk:
                    issue = ValidationIssue(
                        "NON_FK_JOIN",
                        f"Join condition '{on_expr.sql()}' does not match a verified KG foreign-key edge.",
                        severity="ERROR" if self.policy.require_fk_joins else "WARNING",
                    )
                    (violations if self.policy.require_fk_joins else warnings).append(issue)

    def _enforce_limit(self, tree: exp.Expression, warnings: list[ValidationIssue]) -> int:
        limit_node = tree.args.get("limit")
        if limit_node is None:
            tree.set("limit", exp.Limit(expression=exp.Literal.number(self.policy.max_rows)))
            return self.policy.max_rows

        limit_expr = limit_node.expression
        if isinstance(limit_expr, exp.Literal) and limit_expr.is_int:
            requested = int(limit_expr.this)
            if requested <= 0:
                limit_node.set("expression", exp.Literal.number(self.policy.max_rows))
                warnings.append(
                    ValidationIssue(
                        "LIMIT_NORMALIZED",
                        f"Non-positive LIMIT {requested} replaced with max_rows={self.policy.max_rows}.",
                        severity="WARNING",
                    )
                )
                return self.policy.max_rows
            if requested > self.policy.max_rows:
                limit_node.set("expression", exp.Literal.number(self.policy.max_rows))
                warnings.append(
                    ValidationIssue(
                        "LIMIT_CLAMPED",
                        f"Requested LIMIT {requested} clamped to max_rows={self.policy.max_rows}.",
                        severity="WARNING",
                    )
                )
                return self.policy.max_rows
            return requested

        # Non-literal limit expression -> clamp to max_rows
        limit_node.set("expression", exp.Literal.number(self.policy.max_rows))
        warnings.append(
            ValidationIssue(
                "LIMIT_CLAMPED",
                f"Non-literal LIMIT replaced with max_rows={self.policy.max_rows}.",
                severity="WARNING",
            )
        )
        return self.policy.max_rows
