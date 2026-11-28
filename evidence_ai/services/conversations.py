from evidence_ai.errors import ConversationNotFoundError


class ConversationManager:
    def __init__(self, database) -> None:
        self.database = database

    def create(self) -> str:
        return self.database.create_conversation()

    def ensure_exists(self, conversation_id: str) -> None:
        if not self.database.conversation_exists(conversation_id):
            raise ConversationNotFoundError("Conversation was not found.")

    def get_messages(self, conversation_id: str):
        self.ensure_exists(conversation_id)
        return self.database.get_messages(conversation_id)

    def list_recent(self, limit: int = 8):
        return self.database.list_recent_conversations(limit)

    def save_answer(self, message_id: str) -> None:
        self.database.save_answer(message_id)

    def is_answer_saved(self, message_id: str) -> bool:
        return self.database.is_answer_saved(message_id)

    def list_saved_answers(self, limit: int = 50):
        return self.database.list_saved_answers(limit)

    def add_message(
        self,
        conversation_id: str,
        role: str,
        content: str,
        *,
        mode: str | None = None,
        mode_payload: dict | None = None,
    ):
        self.ensure_exists(conversation_id)
        return self.database.save_message(
            conversation_id,
            role,
            content,
            mode=mode,
            mode_payload=mode_payload,
        )

    def add_citations(self, message_id: str, citations, sources: dict) -> None:
        self.database.save_citations(message_id, citations, sources)

