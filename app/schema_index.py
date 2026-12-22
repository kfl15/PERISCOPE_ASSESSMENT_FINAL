"""Describe only registered schema fields. No application rows go to embeddings."""
from app.source_registry import SourceRegistry


_DESCRIPTIONS = {
    "monthly_income": "applicant's monthly earnings, salary or pay",
    "requested_amount": "amount the applicant asked to borrow, sum requested",
    "existing_emi": "outstanding monthly repayments on existing debt",
    "tenure_months": "duration requested for repayment in months",
    "credit_score": "numerical creditworthiness rating",
    "branch": "office where the customer applied",
}


def schema_examples(registry: SourceRegistry) -> dict[str, str]:
    result = {}
    for db in registry.databases.values():
        for table, columns in db.schema.items():
            name = f"{db.source_id}.{table}"
            result[name] = f"Stored records in {table}: " + ", ".join(c["name"] for c in columns)
            for field in columns:
                column = field["name"]
                meaning = _DESCRIPTIONS.get(column, column.replace("_", " "))
                result[f"{name}.{column}"] = f"{table} records: {meaning} ({field['type']})"
    return result
