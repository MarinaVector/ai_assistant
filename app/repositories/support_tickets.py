


from sqlalchemy.orm import Session

from app.db.models import SupportTicket


def save_ticket(db: Session, thread_id: str, description: str) -> int:
    new_ticket = SupportTicket(thread_id=thread_id, description=description)
    db.add(new_ticket)
    db.flush()
    return new_ticket.id
