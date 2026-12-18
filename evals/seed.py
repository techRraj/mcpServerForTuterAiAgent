"""Seed the knowledge base with realistic policy documents for evaluation.

Usage:
    python -m evals.seed
"""
from db import (
    init_db, chunk_text, insert_document, insert_embeddings_batch,
    list_documents, delete_document, get_stats, close_pool,
)
from llm_client import get_embeddings

# NOTE: `source` values MUST match evals/dataset.json exactly.
# Distractor sources are included so top_k=5 is a real retrieval test
# (with only 5 docs, everything gets retrieved and Recall is trivially 100%).
DOCS = [
    # ---------- HR Policy ----------
    {
        "source": "HR Policy",
        "content": (
            "Full-time employees accrue 15 days of paid annual leave each calendar year, "
            "in addition to 8 days of sick leave and 3 days of casual leave. Requests must be "
            "filed through the HR portal at least seven days before the intended start date. "
            "Up to 5 unused annual days may be carried into the next year; the remainder lapses. "
            "Sick leave beyond two consecutive days requires a medical certificate. Unpaid leave "
            "may be granted at the discretion of the department head after all balances are exhausted."
        ),
    },
    {
        "source": "HR Policy",
        "content": (
            "Employees may work remotely up to three days per week with written approval from their "
            "reporting manager. Core collaboration hours are 10:00 to 16:00 IST, during which staff "
            "must be reachable on Slack and available for scheduled calls. A stable broadband "
            "connection and company VPN are mandatory. Fully remote arrangements outside the home "
            "city require HR and department-head sign-off. Equipment remains company property and "
            "must be returned on separation."
        ),
    },
    # ---------- Finance Policy ----------
    {
        "source": "Finance Policy",
        "content": (
            "Out-of-pocket business expenses are reimbursed within 15 business days of finance "
            "approval. Employees must submit itemised receipts through the expense portal within "
            "30 days of the transaction; late submissions are rejected automatically. Claims above "
            "INR 25,000 require department-head sign-off before reaching finance. Approved amounts "
            "are credited with the following payroll cycle. Personal purchases, alcohol and traffic "
            "fines are never reimbursable."
        ),
    },
    # ---------- Engineering Docs ----------
    {
        "source": "Engineering Docs",
        "content": (
            "All service endpoints are protected with JWT bearer tokens. Clients obtain an access "
            "token from POST /auth/login and send it on every request in the Authorization header "
            "as 'Bearer <token>'. Access tokens expire after 60 minutes; refresh tokens are valid "
            "for seven days and are rotated on use. Passwords are hashed with bcrypt. Service-to-service "
            "calls use scoped API keys stored in the secret manager, never in source control."
        ),
    },
    {
        "source": "Engineering Docs",
        "content": (
            "The platform persists all data in PostgreSQL 16 with the pgvector extension enabled. "
            "Document embeddings live in a halfvec column indexed with HNSW using cosine distance "
            "(m=16, ef_construction=64). Relational records for users, departments and conversations "
            "share the same instance. Connections are managed through psycopg_pool with a maximum "
            "of ten connections. Schema changes are versioned and applied as migrations."
        ),
    },
    # ---------- Sales FAQ ----------
    {
        "source": "Sales FAQ",
        "content": (
            "Customers may request a refund within 30 days of delivery provided the item is unused "
            "and in its original packaging. Refunds are issued to the original payment method within "
            "seven business days of the return being received at our warehouse. Return shipping is "
            "free for damaged or incorrect items; otherwise a flat fee of INR 99 applies. Clearance "
            "and personalised items are final sale and cannot be returned."
        ),
    },
    {
        "source": "Sales FAQ",
        "content": (
            "Our support team can be reached by email at support@example.com, by phone on "
            "1800-000-000 (Monday to Saturday, 9 AM to 7 PM IST), or through live chat inside the "
            "customer dashboard. Typical first response time is under four hours. Enterprise "
            "accounts have a dedicated account manager and a 24x7 escalation line. Order numbers "
            "should be included in every request to speed up resolution."
        ),
    },
    # ---------- Medical Reference ----------
    {
        "source": "Medical Reference",
        "content": (
            "Influenza typically presents with sudden onset fever above 38 degrees Celsius, dry "
            "cough, sore throat, muscle aches, headache and pronounced fatigue. Symptoms usually "
            "appear one to four days after exposure. Most otherwise healthy adults recover within "
            "a week, though cough and weakness can linger. Persistent breathlessness, chest pain or "
            "confusion warrants urgent medical assessment. This reference is informational and is "
            "not a substitute for clinical advice."
        ),
    },
    {
        "source": "Medical Reference",
        "content": (
            "Management of the common cold is supportive. Adequate rest and increased fluid intake "
            "prevent dehydration and ease congestion. Saline nasal irrigation, warm fluids and "
            "paracetamol for fever or body aches are reasonable first steps. Antibiotics are not "
            "indicated for uncomplicated viral colds. Symptoms lasting beyond ten days, or worsening "
            "after initial improvement, should be reviewed by a clinician."
        ),
    },
    # ---------- Distractors (make Recall@5 non-trivial) ----------
    {
        "source": "Legal Contract",
        "content": (
            "This Master Services Agreement is entered into between the Provider and the Client. "
            "Confidentiality obligations survive termination by three years. Liability is capped at "
            "the fees paid in the preceding twelve months. Governing law is that of India with "
            "exclusive jurisdiction at Indore, Madhya Pradesh. Either party may terminate for "
            "material breach with thirty days written notice and an opportunity to cure."
        ),
    },
    {
        "source": "Travel Policy",
        "content": (
            "Domestic travel must be booked at least ten days in advance through the approved travel "
            "desk. Economy class is standard for flights under three hours. Hotel limits are tiered "
            "by city category. Per-diem allowances cover meals and local transport and do not require "
            "receipts. International travel requires vice-president approval and a completed "
            "itinerary submitted two weeks ahead."
        ),
    },
    {
        "source": "IT Onboarding",
        "content": (
            "New joiners receive a laptop, VPN credentials and single sign-on accounts on day one. "
            "Full-disk encryption is mandatory and verified by the endpoint agent. Local administrator "
            "rights are not granted by default. Software installs must come from the approved catalogue. "
            "Hardware is refreshed on a three-year cycle and collected by IT on the last working day."
        ),
    },
    {
        "source": "Facilities Guide",
        "content": (
            "Office access cards are issued at reception on the first day and must be worn visibly. "
            "Meeting rooms are reserved through the internal calendar; unclaimed rooms release after "
            "ten minutes. Visitor passes require a host employee to sign in advance. The cafeteria "
            "operates from 8 AM to 6 PM. Parking is allotted by seniority and lottery for two-wheelers."
        ),
    },
    {
        "source": "Marketing Plan",
        "content": (
            "The third-quarter campaign focuses on tier-two city expansion. Budget is split across "
            "paid search, regional influencer partnerships and vernacular video. Success is measured "
            "on qualified signups rather than impressions. Brand guidelines require the primary "
            "logo lockup on all creative and prohibit discount-led messaging in premium segments."
        ),
    },
    {
        "source": "Security Handbook",
        "content": (
            "Report suspected phishing to security@example.com within one hour of receipt. Multi-factor "
            "authentication is enforced on all corporate accounts without exception. Sharing credentials "
            "is a disciplinary offence. Laptops must lock after five minutes of inactivity. Third-party "
            "vendors handling personal data require a completed security review before contract signature."
        ),
    },
]


def main() -> None:
    init_db()

    # Idempotent: remove previously seeded docs so re-runs don't duplicate chunks.
    old = [d for d in list_documents() if (d.get("metadata") or {}).get("seed")]
    for d in old:
        delete_document(d["id"])          # embeddings cascade-delete
    if old:
        print(f"[CLEAN] Removed {len(old)} previously seeded chunks")

    # Mirror the production ingestion path: chunk -> batch embed -> batch insert
    chunks = []
    for doc in DOCS:
        parts = chunk_text(doc["content"])
        for i, part in enumerate(parts):
            chunks.append({
                "content": part,
                "source": doc["source"],
                "metadata": {"seed": True, "chunk_index": i, "total_chunks": len(parts)},
            })

    print(f"[EMBED] Encoding {len(chunks)} chunks from {len(DOCS)} documents...")
    vectors = get_embeddings([c["content"] for c in chunks])   # one batched call

    pairs = []
    for c, vec in zip(chunks, vectors):
        doc_id = insert_document(
            content=c["content"], source=c["source"], metadata=c["metadata"]
        )
        pairs.append((doc_id, vec))

    insert_embeddings_batch(pairs)

    print(f"[OK] Seeded {len(pairs)} chunks")
    print(f"[STATS] {get_stats()}")
    print("\nNext:  python -m evals.run")
    close_pool()


if __name__ == "__main__":
    main()
    