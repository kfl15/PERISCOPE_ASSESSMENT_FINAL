"""Reference utterances for cosine matching. Keep evaluation questions separate."""

INTENT_EXAMPLES = {
    "documents": (
        "How much financing is available to grow my company?",
        "What is the borrowing ceiling under this product?",
        "Which fees and interest rates apply to borrowers?",
        "What do the lending guidelines require for consumer credit?",
        "If I miss an instalment, what will the bank charge?",
        "ব্যাংক থেকে কত টাকা ঋণ নেওয়া যায়?",
        "ঋণের শর্ত ও খরচ কী কী?",
        "Dokane notun maal kinte bank theke koto dhar nite parbo?",
        "Byabsha boro korte rin er limit koto?",
        "Kisti dite deri hole ki hobe?",
    ),
    "database": (
        "Among all applicants, what is the largest sum anyone asked for?",
        "Which customer has the highest salary?",
        "Give the mean earnings across borrowers.",
        "Count records in the applications table.",
        "Break down the number of requests by office.",
        "আবেদনকারীদের গড় আয় কত?",
        "কতজন ঋণের জন্য আবেদন করেছেন?",
        "Kon branch e beshi abedon poreche?",
    ),
    "loan": (
        "Does applicant 428 meet the lending criteria?",
        "Work out the instalment and debt ratio for application 583.",
        "What rate will the bank offer applicant 321?",
        "আবেদন ৩২১ এর মাসিক কিস্তি কত?",
        "আবেদনকারী ৪২৮ কি ঋণ পাবেন?",
        "Applicant 321 ki loan pabe?",
    ),
    "hybrid": (
        "Does the amount sought by applicant 428 exceed the product ceiling?",
        "Contrast recorded customer incomes with the bank's lending requirements.",
        "Check this application against the latest rules.",
        "Compare a customer's figures with the portfolio mean.",
        "আবেদনের অঙ্ক কি ব্যাংকের নীতিমালার সীমা ছাড়িয়েছে?",
        "Policy er sathe applicant 321 er income miliye dekho.",
    ),
    "conversation": (
        "Greetings!", "I appreciate your help.", "Have a nice day.",
        "কেমন আছেন?", "অনেক ধন্যবাদ", "Kemon acho?",
    ),
}
