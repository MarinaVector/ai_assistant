BILLING_ID = "demo-billing-1"


def read_subscription():
    return {
        "plan": "Pro",
        "status": "active",
        "billing_id": BILLING_ID,
    }


def read_payment_history(billing_id):
    if billing_id != BILLING_ID:
        return "Аккаунт не найден"
    
    return [
        {"date": "2026-11-15", "amount": 1490, "status": "paid"},
        {"date": "2026-10-15", "amount": 1490, "status": "paid"},
    ]
