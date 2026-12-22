from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from app.models import RouteDecision, RoutingEvidence
from app.query_planner import choose_plan

if TYPE_CHECKING:
    from app.source_registry import SourceRegistry


_CONVERSATION = re.compile(
    r"^\s*(hi|hello|hey|thanks|thank you|good morning|good afternoon|good evening|bye|"
    r"হাই|হ্যালো|ধন্যবাদ|বিদায়)[.!? ]*$",
    re.IGNORECASE,
)
_BANGLA_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
_APPLICATION_ID_PATTERNS = (
    re.compile(
        r"\b(?:application|applicant|app)\s*(?:id|number|no\.?|#)?\s*[:=-]?\s*(\d{1,10})\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:আবেদন|আবেদনকারী)(?:র)?\s*"
        r"(?:আইডি|নম্বর|নং|#)?\s*[:=-]?\s*(\d{1,10})"
    ),
)
_NUMBER = re.compile(r"\d+(?:[.,]\d+)?%?")
_NAMED_ENTITY = re.compile(r"\b(?:[A-Z]{2,}|[A-Z][a-z]{2,})\b")
_ENTITY_STOPWORDS = {
    "what", "which", "where", "when", "how", "show", "compare", "tell", "please",
}
_PRODUCT_TERMS = (
    "personal loan",
    "sme loan",
    "personal",
    "sme",
    "ব্যক্তিগত ঋণ",
    "এসএমই ঋণ",
)
_MULTI_SOURCE_CONNECTORS = {
    "compare", "against", "according to", "versus", "vs", "তুলনা", "অনুযায়ী",
}
_HARD_LOAN_SIGNALS = {
    "eligible", "eligibility", "emi", "monthly emi", "dbr", "decision",
    "interest rate", "rate", "যোগ্য", "কিস্তি", "সিদ্ধান্ত", "সুদের হার",
}
_AGGREGATION_SIGNALS = {
    "how many", "list all", "group by", "count", "total", "average",
    "sum", "maximum", "minimum", "কতটি", "গড়", "মোট",
}

# These maps intentionally stay small so an assessor can understand and tune them.
ROUTE_SIGNALS: dict[str, dict[str, float]] = {
    "documents": {
        "processing fee": 2,
        "late payment": 2,
        "credit policy": 2,
        "product sheet": 2,
        "personal loan": 2,
        "sme growth loan": 2,
        "policy": 1,
        "guideline": 1,
        "circular": 1,
        "নীতি": 1,
        "কাগজপত্র": 1,
        "প্রসেসিং ফি": 2,
        "জরিমানা": 1,
        "ব্যক্তিগত ঋণ": 2,
        "ব্যক্তিগত ঋণের": 2,
        "মাসিক আয়": 2,
    },
    "database": {
        "how many": 2,
        "list all": 2,
        "group by": 2,
        "count": 1,
        "total": 1,
        "average": 1,
        "sum": 1,
        "maximum": 1,
        "minimum": 1,
        "database": 1,
        "কতটি": 2,
        "গড়": 1,
        "মোট": 2,
    },
    "loan": {
        "monthly emi": 2,
        "credit score": 2,
        "requested amount": 2,
        "interest rate": 2,
        "eligible": 1,
        "emi": 1,
        "dbr": 1,
        "applicant": 1,
        "application": 1,
        "loan": 1,
        "আবেদন": 1,
        "আবেদনকারী": 1,
        "যোগ্য": 1,
        "কিস্তি": 1,
        "ঋণ": 1,
    },
}

_LEGACY_DATABASE_TERMS = {
    "count", "total", "average", "sum", "maximum", "minimum", "record", "row", "table",
    "database", "latest", "earliest", "list", "how many", "compare", "group", "per",
}
_LEGACY_DOCUMENT_TERMS = {
    "policy", "document", "pdf", "guideline", "procedure", "rule", "according", "manual",
    "report", "section", "page", "stated", "mentioned", "describe", "explain",
}
_LEGACY_APPLICATION_ID = re.compile(r"\b(10\d{2})\b")
_LEGACY_LOAN_TERMS = {
    "applicant", "application", "eligible", "eligibility", "emi", "dbr",
    "আবেদন", "আবেদনকারী", "যোগ্য", "কিস্তি",
}
_ALL_TOOLS = (
    "search_documents",
    "inspect_databases",
    "query_database",
    "get_application",
    "calc_emi",
    "check_eligibility",
)


def _tokens(text: str) -> tuple[str, ...]:
    """Convert English or Bangla text into normalized complete-word tokens.

    Main target is to make the user's question and routing signals comparable.
    It converts Bangla digits, uses lowercase, keeps Bangla character marks,
    and separates words without dropping stopwords.
    """
    output: list[str] = []
    current: list[str] = []
    for character in (text or "").translate(_BANGLA_DIGITS).casefold():
        category = unicodedata.category(character)
        if category[0] in {"L", "N", "M"}:
            current.append(character)
        elif character in {"-", "'", "’"} and current:
            current.append(character)
        elif current:
            output.append("".join(current).rstrip("-'’"))
            current = []
    if current:
        output.append("".join(current).rstrip("-'’"))
    return tuple(item for item in output if item)


def _contains_tokens(query_tokens: tuple[str, ...], signal: str) -> bool:
    """Return True when a complete signal word or phrase is in the query tokens.

    Main target is to match routing signals as consecutive complete tokens,
    preventing a short signal such as "per" from matching inside "personal".
    """
    signal_tokens = _tokens(signal)
    width = len(signal_tokens)
    if not width or width > len(query_tokens):
        return False
    return any(
        query_tokens[index:index + width] == signal_tokens
        for index in range(len(query_tokens) - width + 1)
    )


def extract_application_id(question: str) -> int | None:
    """Return an explicitly labelled application ID, not an arbitrary number.

    Main target is to find the application ID in the user's question.
    """
    normalized = (question or "").translate(_BANGLA_DIGITS)
    for pattern in _APPLICATION_ID_PATTERNS:
        match = pattern.search(normalized)
        if match:
            return int(match.group(1))
    return None


def _semantic_application_id(query: str, extracted: int | None) -> int | None:
    """Handle common label variants while rejecting dates and currency amounts."""
    normalized = query.translate(_BANGLA_DIGITS)
    if extracted is None:
        prefix = re.search(r"\b(?:aplicant|customer)\s+(\d{1,10})\b", normalized, re.I)
        suffix = re.search(r"(?<!\d)(\d{1,10})\s*নম্বর\s*আবেদনকারী", normalized)
        match = prefix or suffix
        if not match:
            return None
        extracted = int(match.group(1))
    amount_or_date = rf"(?<!\d)0*{extracted}(?:[.,/-]\d|\s*(?:%|BDT\b|টাকা))"
    return None if re.search(amount_or_date, normalized, re.I) else extracted


def _require_sources(
    decision: RouteDecision,
    tokens: tuple[str, ...],
    lexical: dict[str, float],
    has_documents: bool,
    has_database: bool,
) -> RouteDecision:
    """Bind multi-source plans to the minimum tools that can supply their evidence."""
    required = []
    if decision.application_id is not None:
        required.append("check_eligibility")
    policy = lexical["documents"] or not lexical["database"]
    if has_documents and (decision.application_id is None or policy):
        required.append("search_documents")
    aggregate = any(_contains_tokens(tokens, term) for term in _AGGREGATION_SIGNALS)
    if has_database and (decision.application_id is None or "search_documents" not in required or aggregate):
        required.append("query_database")
    allowed = required + (["inspect_databases"] if "query_database" in required else [])
    return replace(
        decision, strategy="multi_source", required_tools=tuple(required), allowed_tools=tuple(allowed)
    )


class QueryRouter:
    """Create an explainable execution plan before the agent runs a tool."""

    def __init__(
        self,
        *,
        client: Any | None = None,
        model: str | None = None,
        mode: str = "adaptive",
        confidence_threshold: float = 0.80,
        resolver_enabled: bool = True,
    ) -> None:
        self.client = client
        self.model = model
        self.mode = mode if mode in {"legacy", "adaptive", "semantic"} else "adaptive"
        self.confidence_threshold = max(0.0, min(float(confidence_threshold), 1.0))
        self.resolver_enabled = resolver_enabled # controls whether unclear questions may use the LLM resolver.

    def plan(self, query: str, registry: SourceRegistry, has_documents: bool,
             *, evidence: RoutingEvidence | None = None) -> RouteDecision:
        """Select a tool plan using the configured routing mode."""
        if self.mode == "semantic":
            if evidence is None or evidence.query != query:
                raise ValueError("Semantic mode requires evidence for this question")
            return self._semantic_plan(query, registry, has_documents, evidence)
        if self.mode == "legacy":
            return self._legacy_plan(query, registry, has_documents)
        return self._adaptive_plan(query, registry, has_documents, allow_resolver=True)

    def _semantic_plan(self, query: str, registry: SourceRegistry,
                       has_documents: bool, evidence: RoutingEvidence) -> RouteDecision:
        """Balance intent similarity with supporting passages and schema evidence."""
        if evidence.error:
            fallback = self._adaptive_plan(query, registry, has_documents, allow_resolver=False)
            invalid_id = fallback.application_id != _semantic_application_id(query, fallback.application_id)
            if fallback.intent == "hybrid" or invalid_id:
                return self._decision("clarify", "Semantic evidence unavailable.", confidence=0)
            return replace(fallback, reason=f"Degraded to adaptive routing. {fallback.reason}")
        lexical, matched, app_id = self._score(query, registry, has_documents)
        app_id = _semantic_application_id(query, app_id)
        raw = evidence.similarities
        scores = {key: raw[key] for key in ("documents", "database", "loan")}
        options = set()
        if has_documents:
            options.add("documents")
        if registry.databases:
            options.add("database")
            if app_id is not None:
                options.add("loan")
        if _CONVERSATION.fullmatch(query):
            return self._decision("conversation", "Greeting", confidence=0.98)

        # Schema descriptions are typically shorter and score higher than passages.
        # Limit both the corroborating signal and the exact-match contribution.
        contrast = evidence.passage_similarity - evidence.schema_similarity
        if has_documents and registry.databases:
            adjustment = max(-0.04, min(0.04, (contrast + 0.08) * 0.2))
            scores["documents"] += adjustment
            scores["database"] -= adjustment
        for key in scores:
            scores[key] += min(lexical[key], 4) * 0.01
            matched[key].append(f"intent_cosine:{raw[key]:.3f}")
        matched["documents"].append(f"passage:{evidence.passage_similarity:.3f}")
        matched["database"].append(f"{evidence.schema_match}:{evidence.schema_similarity:.3f}")

        tokens = _tokens(query)
        mixed = any(_contains_tokens(tokens, word) for word in _MULTI_SOURCE_CONNECTORS)
        if len(options) >= 2:
            options.add("hybrid")
            scores["hybrid"] = raw["hybrid"] + (0.06 if mixed else 0)
            # An explicit record-to-policy comparison needs both sources even
            # when the loan classifier strongly recognizes the calculation.
            if mixed and app_id is not None and (lexical["documents"] or lexical["database"]):
                scores["hybrid"] = max(scores["hybrid"], max(scores.values()) + 0.05)
            matched["hybrid"] = [f"intent_cosine:{raw['hybrid']:.3f}", f"score:{scores['hybrid']:.3f}"]
        if app_id is not None and not mixed and any(
            _contains_tokens(tokens, x) for x in _HARD_LOAN_SIGNALS
        ):
            scores["loan"] += 0.08
        ranked = sorted(options, key=lambda k: (-scores[k], k))
        winner = ranked[0] if ranked else "clarify"
        best = scores.get(winner, 0.0)
        margin = best - scores[ranked[1]] if len(ranked) > 1 else 0.0
        if raw["conversation"] > max(0.65, best + 0.15) and not app_id:
            return self._decision("conversation", "Social intent", confidence=raw["conversation"])

        # A missing source should not turn a clear policy question into a SQL query.
        missing = any(
            raw[name] > best + 0.025 for name in ("database", "documents") if name not in options
        )
        uncertain = missing or best < 0.42 or margin < 0.025
        used = accepted = False
        reason = "Semantic intent supported by source evidence."
        if uncertain:
            reason = "Weak or conflicting source evidence."
            winner = "clarify"
            if options and not missing and self.resolver_enabled and self.client and self.model:
                used = True
                try:
                    winner = choose_plan(self.client, self.model, query, options)
                    accepted = True
                    reason = "Validated planner selection for ambiguous evidence."
                except Exception:
                    reason = "Planner unavailable or invalid. No tool selected."
        decision = self._decision(
            winner, reason, confidence=best if not uncertain else 0.0,
            margin=margin, scores=scores, matched=matched, application_id=app_id,
        )
        if winner == "hybrid":
            decision = _require_sources(
                decision, tokens, lexical, has_documents, bool(registry.databases)
            )
        return replace(decision, resolver_used=used, resolver_accepted=accepted)

    @staticmethod
    def _strategy(intent: str) -> tuple[str, str | None, tuple[str, ...]]:
        if intent in {"conversation", "clarify"}:
            return "no_tools", None, ()
        if intent == "loan":
            return "direct", "check_eligibility", ("check_eligibility",)
        if intent == "documents":
            return "direct", "search_documents", ("search_documents",)
        if intent == "database":
            return "restricted_agent", "inspect_databases", (
                "inspect_databases", "query_database",
            )
        return "full_agent", None, _ALL_TOOLS

    def _decision(
        self,
        intent: str,
        reason: str,
        *,
        confidence: float,
        margin: float = 0.0,
        scores: dict[str, float] | None = None,
        matched: dict[str, list[str]] | None = None,
        application_id: int | None = None,
    ) -> RouteDecision:
        """Build the final routing plan from an already selected intent.

        Main target is to place the intent, reason, confidence, scores, matched
        signals, application ID, execution strategy, and allowed tools into one
        RouteDecision object that the agent can follow.
        """
        scores = scores or {"documents": 0.0, "database": 0.0, "loan": 0.0}
        matched = matched or {"documents": [], "database": [], "loan": []}
        strategy, primary_tool, allowed_tools = self._strategy(intent)
        return RouteDecision(
            intent=intent,
            reason=reason,
            confidence=round(max(0.0, min(confidence, 1.0)), 4),
            winning_margin=round(max(0.0, margin), 4),
            strategy=strategy,
            primary_tool=primary_tool,
            allowed_tools=allowed_tools,
            document_score=float(scores["documents"]),
            database_score=float(scores["database"]),
            loan_score=float(scores["loan"]),
            matched_signals={name: tuple(values) for name, values in matched.items()},
            application_id=application_id,
            fallback_route=("hybrid" if intent not in {"conversation", "hybrid"} else None),
        )

    def _score(
        self,
        query: str,
        registry: SourceRegistry,
        has_documents: bool,
    ) -> tuple[dict[str, float], dict[str, list[str]], int | None]:
        """Collect routing evidence from the user's question.

        Main target is to calculate document, database, and loan scores from
        matched signals, application IDs, database schema, and document names.
        It returns the scores and evidence; it does not select the final intent.
        """
        query_tokens = _tokens(query)
        scores = {"documents": 0.0, "database": 0.0, "loan": 0.0}
        matched: dict[str, list[str]] = {"documents": [], "database": [], "loan": []}

        for route, signals in ROUTE_SIGNALS.items():
            for signal, weight in signals.items():
                if _contains_tokens(query_tokens, signal):
                    scores[route] += weight
                    matched[route].append(f"{signal}:+{weight:g}")

        application_id = extract_application_id(query)
        if application_id is not None:
            scores["loan"] += 2
            matched["loan"].append("explicit_application_id:+2")
        elif has_documents and scores["loan"]:
            # Without an application ID, loan terms describe a product or policy
            # question, so document evidence is safer than the applicant service.
            scores["documents"] += scores["loan"]
            matched["documents"].append(
                f"general_loan_policy:+{scores['loan']:g}"
            )

        query_set = set(query_tokens)
        schema_matches: set[str] = set()
        for database in registry.databases.values():
            schema_matches.update(query_set & set(_tokens(database.schema_text())))
        for token in sorted(schema_matches)[:3]:
            scores["database"] += 1
            matched["database"].append(f"schema:{token}:+1")
        if schema_matches and any(
            _contains_tokens(query_tokens, signal)
            for signal in _AGGREGATION_SIGNALS
        ):
            scores["database"] += 1
            matched["database"].append("aggregation+schema:+1")

        document_matches: set[str] = set()
        if has_documents:
            for document in registry.documents:
                document_matches.update(query_set & set(_tokens(document.stem)))
        for token in sorted(document_matches)[:2]:
            scores["documents"] += 1
            matched["documents"].append(f"document_name:{token}:+1")

        return scores, matched, application_id

    def _adaptive_plan(
        self,
        query: str,
        registry: SourceRegistry,
        has_documents: bool,
        *,
        allow_resolver: bool,
    ) -> RouteDecision:
        """Select the final intent using the new adaptive Router V2 logic.

        Main target is to use scores, special routing rules, confidence, and
        winning margin to choose a safe route. If the result is unclear, it may
        ask the LLM resolver to interpret the question once.
        """
        query = query.strip()
        if _CONVERSATION.match(query):
            return self._decision(
                "conversation",
                "A simple conversational message does not require tools.",
                confidence=0.98,
            )

        scores, matched, application_id = self._score(query, registry, has_documents)
        available_routes = {"documents"} if has_documents else set()
        if registry.databases:
            available_routes.add("database")
            if application_id is not None:
                available_routes.add("loan")

        query_tokens = _tokens(query)
        has_connector = any(
            _contains_tokens(query_tokens, item) for item in _MULTI_SOURCE_CONNECTORS
        )
        strong_routes = [name for name in available_routes if scores[name] >= 2]
        if has_connector and len(strong_routes) >= 2:
            return self._decision(
                "hybrid",
                "The question explicitly connects multiple sources with strong matching signals.",
                confidence=0.90,
                scores=scores,
                matched=matched,
                application_id=application_id,
            )

        hard_loan = application_id is not None and any(
            _contains_tokens(query_tokens, signal) for signal in _HARD_LOAN_SIGNALS
        )
        if hard_loan and registry.databases:
            return self._decision(
                "loan",
                "An explicit application ID and loan-decision term require deterministic eligibility logic.",
                confidence=0.98,
                margin=max(
                    scores["loan"] - max(scores["documents"], scores["database"]),
                    0.0,
                ),
                scores=scores,
                matched=matched,
                application_id=application_id,
            )

        if not registry.databases and has_documents:
            return self._decision(
                "documents",
                "Only document sources are available.",
                confidence=0.95,
                scores=scores,
                matched=matched,
                application_id=application_id,
            )
        if not has_documents and registry.databases:
            return self._decision(
                "database",
                "Only database sources are available.",
                confidence=0.95,
                scores=scores,
                matched=matched,
                application_id=application_id,
            )

        ranked = sorted(
            ((name, scores[name]) for name in available_routes),
            key=lambda item: item[1],
            reverse=True,
        )
        if ranked:
            top_route, top_score = ranked[0]
            second_score = ranked[1][1] if len(ranked) > 1 else 0.0
        else:
            top_route, top_score, second_score = "hybrid", 0.0, 0.0
        margin = top_score - second_score
        strength = min(top_score / 4.0, 1.0)
        separation = min(max(margin, 0.0) / 3.0, 1.0)
        confidence = 0.6 * strength + 0.4 * separation

        if confidence >= self.confidence_threshold and margin >= 1.0:
            return self._decision(
                top_route,
                f"Weighted signals select {top_route} with a clear winning margin.",
                confidence=confidence,
                margin=margin,
                scores=scores,
                matched=matched,
                application_id=application_id,
            )

        unresolved = self._decision(
            "hybrid",
            "Deterministic signals are weak or too close to choose a safe direct route.",
            confidence=confidence,
            margin=margin,
            scores=scores,
            matched=matched,
            application_id=application_id,
        )
        if not allow_resolver or not self.resolver_enabled or self.client is None or not self.model:
            return unresolved
        return self._resolve(query, registry, has_documents, unresolved)

    @staticmethod
    def _critical_terms(question: str) -> tuple[str, ...]:
        """Find important facts that an interpreted question must preserve.

        Main target is to collect numbers, product names, named entities, and
        quoted text from the user's original question so the LLM resolver cannot
        silently remove or change them.
        """
        normalized = question.translate(_BANGLA_DIGITS).casefold()
        terms = {
            match.group(0).replace(",", "") for match in _NUMBER.finditer(normalized)
        }
        normalized_tokens = _tokens(normalized)
        for product in _PRODUCT_TERMS:
            if _contains_tokens(normalized_tokens, product):
                terms.add(product)
        for match in _NAMED_ENTITY.finditer(question):
            entity = match.group(0).casefold()
            if entity not in _ENTITY_STOPWORDS:
                terms.add(entity)
        for match in re.finditer(r"[\"“”']([^\"“”']{2,})[\"“”']", question):
            terms.add(match.group(1).casefold().strip())
        return tuple(sorted(terms))

    @staticmethod
    def _valid_rewrite(original: str, interpreted: str) -> tuple[bool, tuple[str, ...]]:
        """Check that an LLM rewrite keeps the user's important facts unchanged.

        Main target is to reject a rewritten question when it changes a number
        or removes a critical term. It returns the validation result together
        with the critical terms found in the original question.
        """
        critical = QueryRouter._critical_terms(original)
        original_numbers = {
            match.group(0).replace(",", "")
            for match in _NUMBER.finditer(original.translate(_BANGLA_DIGITS))
        }
        interpreted_numbers = {
            match.group(0).replace(",", "")
            for match in _NUMBER.finditer(interpreted.translate(_BANGLA_DIGITS))
        }
        if original_numbers != interpreted_numbers:
            return False, critical
        interpreted_tokens = _tokens(interpreted)
        for term in critical:
            if not _NUMBER.fullmatch(term) and not _contains_tokens(interpreted_tokens, term):
                return False, critical
        return True, critical

    @staticmethod
    def _json_object(text: str) -> dict[str, Any]:
        match = re.search(r"\{[\s\S]*\}", text or "")
        if not match:
            raise ValueError("Resolver did not return a JSON object.")
        value = json.loads(match.group(0))
        if not isinstance(value, dict):
            raise ValueError("Resolver output must be a JSON object.")
        return value

    def _resolve(
        self,
        query: str,
        registry: SourceRegistry,
        has_documents: bool,
        unresolved: RouteDecision,
    ) -> RouteDecision:
        prompt = {
            "question": query,
            "routes": {
                "loan": "one application ID's EMI, DBR, rate, eligibility, or decision",
                "documents": "policy, product, fee, guideline, FAQ, penalty, or procedure",
                "database": "counts, lists, comparisons, rows, or aggregations",
                "hybrid": "a request that genuinely needs more than one source",
            },
            "document_names": [path.name for path in registry.documents],
            "database_schema": registry.schema_prompt(),
        }
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                temperature=0,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Interpret one unclear banking question. Correct spelling and add only useful "
                            "domain wording, but preserve every number, application ID, product name, named "
                            "entity, and meaningful original term. Return JSON only with keys "
                            "interpreted_question, predicted_intent, preserved_terms, summary, and confidence. "
                            "Do not answer the question and do not select tools."
                        ),
                    },
                    {"role": "user", "content": json.dumps(prompt, ensure_ascii=False)},
                ],
            )
            content = (response.choices[0].message.content or "").strip()
            data = self._json_object(content)
            interpreted = str(data.get("interpreted_question") or "").strip()
            summary = str(data.get("summary") or "").strip()
            predicted_intent = str(data.get("predicted_intent") or "").strip()
            raw_confidence = str(data.get("confidence", 0.0)).strip().rstrip("%")
            try:
                resolver_confidence = float(raw_confidence)
            except ValueError:
                resolver_confidence = 0.0
            if resolver_confidence > 1.0:
                resolver_confidence /= 100.0
            resolver_confidence = max(0.0, min(resolver_confidence, 1.0))
            if not interpreted or not predicted_intent:
                raise ValueError("Resolver returned an incomplete interpretation.")
            valid, critical_terms = self._valid_rewrite(query, interpreted)
            if not valid:
                return replace(
                    unresolved,
                    reason=(
                        "The resolver rewrite changed a critical fact, so the original question "
                        "is authoritative."
                    ),
                    resolver_used=True,
                    resolver_accepted=False,
                    interpretation_summary=summary or None,
                    preserved_terms=critical_terms,
                    resolver_confidence=resolver_confidence,
                )

            rerouted = self._adaptive_plan(
                interpreted,
                registry,
                has_documents,
                allow_resolver=False,
            )
            return replace(
                rerouted,
                reason=f"The validated interpretation was rerouted deterministically. {rerouted.reason}",
                interpreted_question=interpreted,
                interpretation_summary=summary or None,
                preserved_terms=critical_terms,
                resolver_confidence=resolver_confidence,
                resolver_used=True,
                resolver_accepted=True,
            )
        except Exception as exc:
            return replace(
                unresolved,
                reason=(
                    "The resolver failed safely; the original question will use the full agent "
                    f"({type(exc).__name__})."
                ),
                resolver_used=True,
                resolver_accepted=False,
            )

    def _legacy_plan(
        self,
        query: str,
        registry: SourceRegistry,
        has_documents: bool,
    ) -> RouteDecision:
        """Select an intent using the previous router's simpler logic.

        Main target is to preserve the original keyword-based routing behaviour
        so it can still run and be compared fairly with the adaptive Router V2.
        """
        if _CONVERSATION.match(query):
            return self._decision(
                "conversation",
                "Simple conversational message; tools are unnecessary.",
                confidence=0.98,
            )

        lowered = query.lower()
        legacy_id = _LEGACY_APPLICATION_ID.search(query)
        if legacy_id and any(term in lowered for term in _LEGACY_LOAN_TERMS):
            decision = self._decision(
                "loan",
                "An application ID and loan-decision term require deterministic loan tools.",
                confidence=0.98,
                application_id=int(legacy_id.group(1)),
            )
            return replace(
                decision,
                strategy="full_agent",
                primary_tool=None,
                allowed_tools=_ALL_TOOLS,
            )

        query_tokens = set(_tokens(query))
        database_score = sum(1 for term in _LEGACY_DATABASE_TERMS if term in lowered)
        document_score = sum(1 for term in _LEGACY_DOCUMENT_TERMS if term in lowered)
        for database in registry.databases.values():
            database_score += 2.0 * len(
                query_tokens & set(_tokens(database.schema_text()))
            )
        for document in registry.documents:
            document_score += 1.5 * len(
                query_tokens & set(_tokens(document.stem))
            )

        if not registry.databases and has_documents:
            intent, reason = "documents", "Only document sources are available."
        elif not has_documents and registry.databases:
            intent, reason = "database", "Only database sources are available."
        elif database_score >= document_score + 2:
            intent = "database"
            reason = "Query terms strongly match database schema or aggregation language."
        elif document_score >= database_score + 2:
            intent = "documents"
            reason = "Query terms strongly match document or policy language."
        else:
            intent = "hybrid"
            reason = "The source is ambiguous; let the tool-calling model inspect both."

        decision = self._decision(
            intent,
            reason,
            confidence=0.0,
            scores={
                "documents": float(document_score),
                "database": float(database_score),
                "loan": 0.0,
            },
        )
        if intent != "conversation":
            decision = replace(
                decision,
                strategy="full_agent",
                primary_tool=None,
                allowed_tools=_ALL_TOOLS,
            )
        return decision
