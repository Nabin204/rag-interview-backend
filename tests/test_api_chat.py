OFFICE_TEXT = (
    "The Palm Mind office is located in Kathmandu.\n\n"
    "The interview process has three rounds: screening, technical and final."
)


def upload_office_doc(ctx):
    response = ctx.client.post(
        "/api/documents/upload",
        files={"file": ("info.txt", OFFICE_TEXT.encode())},
        data={"chunking_strategy": "recursive", "chunk_size": 60, "chunk_overlap": 0},
    )
    assert response.status_code == 201
    return response.json()["id"]


def chat(ctx, message, session_id=None, **extra):
    payload = {"message": message, **extra}
    if session_id:
        payload["session_id"] = session_id
    response = ctx.client.post("/api/chat", json=payload)
    assert response.status_code == 200, response.text
    return response.json()


# ---------------- RAG ----------------
def test_question_is_answered_from_retrieved_context(ctx):
    upload_office_doc(ctx)
    body = chat(ctx, "Where is the office located?")
    assert body["intent"] == "question"
    assert body["answer"] == "FAKE ANSWER"
    assert body["sources"][0]["filename"] == "info.txt"
    sent_to_llm = ctx.llm.text_calls[0][-1]["content"]
    assert "Kathmandu" in sent_to_llm and "Where is the office located?" in sent_to_llm


def test_question_without_documents_does_not_call_llm(ctx):
    body = chat(ctx, "Anything?")
    assert "upload" in body["answer"].lower()
    assert ctx.llm.text_calls == []


def test_multi_turn_history_is_kept_in_redis_and_sent_to_llm(ctx):
    upload_office_doc(ctx)
    first = chat(ctx, "Where is the office located?")
    sid = first["session_id"]
    chat(ctx, "How many interview rounds are there?", session_id=sid)

    second_call = ctx.llm.text_calls[1]
    assert [m["role"] for m in second_call] == ["user", "assistant", "user"]
    assert "Where is the office located?" in second_call[0]["content"]

    history = ctx.client.get(f"/api/chat/{sid}/history").json()["messages"]
    assert len(history) == 4
    assert history[1]["content"] == "FAKE ANSWER"


def test_history_is_limited_to_last_10_messages(ctx):
    upload_office_doc(ctx)
    sid = chat(ctx, "q0")["session_id"]
    for i in range(1, 8):
        chat(ctx, f"q{i}", session_id=sid)
    history = ctx.memory.get_history(sid)
    assert len(history) == 10
    assert history[-2]["content"] == "q7"


def test_sessions_are_separate_and_can_be_cleared(ctx):
    upload_office_doc(ctx)
    a = chat(ctx, "hello there")["session_id"]
    b = chat(ctx, "hello again")["session_id"]
    assert a != b
    assert ctx.client.delete(f"/api/chat/{a}").status_code == 204
    assert ctx.client.get(f"/api/chat/{a}/history").json()["messages"] == []
    assert len(ctx.client.get(f"/api/chat/{b}/history").json()["messages"]) == 2


def test_chat_validates_input(ctx):
    assert ctx.client.post("/api/chat", json={"message": ""}).status_code == 422
    assert ctx.client.post("/api/chat", json={"message": "hi", "session_id": "bad id!"}).status_code == 422


# ---------------- Interview booking ----------------
def test_booking_asks_one_field_at_a_time_then_saves_and_confirms(ctx):
    ctx.llm.json_queue = [
        {"intent": "book_interview"},
        {"intent": "book_interview", "name": "Ram Sharma"},
        {"intent": "book_interview", "email": "ram@example.com"},
        {"intent": "book_interview", "date": "2099-01-15"},
        {"intent": "book_interview", "time": "14:30"},
    ]
    first = chat(ctx, "I want to book an interview")
    sid = first["session_id"]
    assert first["intent"] == "booking" and "full name" in first["answer"]
    assert ctx.memory.get_booking_state(sid) == {}

    assert "email" in chat(ctx, "Ram Sharma", sid)["answer"]
    assert "date" in chat(ctx, "ram@example.com", sid)["answer"]
    assert ctx.memory.get_booking_state(sid) == {"name": "Ram Sharma", "email": "ram@example.com"}
    assert "time" in chat(ctx, "15 January 2099", sid)["answer"]

    final = chat(ctx, "2:30 pm", sid)
    assert final["booking_id"] == 1
    assert "booked" in final["answer"] and "2099-01-15" in final["answer"] and "14:30" in final["answer"]
    assert ctx.memory.get_booking_state(sid) is None  # state cleared after saving

    saved = ctx.client.get("/api/bookings").json()
    assert len(saved) == 1
    assert saved[0]["name"] == "Ram Sharma"
    assert saved[0]["email"] == "ram@example.com"
    assert saved[0]["interview_date"] == "2099-01-15"
    assert saved[0]["interview_time"].startswith("14:30")


def test_booking_with_everything_in_one_message(ctx):
    ctx.llm.json_queue = [
        {"intent": "book_interview", "name": "Sita Rai", "email": "sita@example.com",
         "date": "2099-05-01", "time": "10:00"}
    ]
    body = chat(ctx, "Book me: Sita Rai, sita@example.com, 1 May 2099 at 10am")
    assert body["booking_id"] == 1
    assert len(ctx.client.get("/api/bookings").json()) == 1


def test_invalid_email_is_rejected_and_asked_again(ctx):
    ctx.llm.json_queue = [
        {"intent": "book_interview", "name": "Ram Sharma"},
        {"intent": "book_interview", "email": "not-an-email"},
    ]
    sid = chat(ctx, "book an interview, I'm Ram Sharma")["session_id"]
    body = chat(ctx, "not-an-email", sid)
    assert "doesn't look valid" in body["answer"] and "email" in body["answer"]
    assert "email" not in ctx.memory.get_booking_state(sid)


def test_past_date_is_rejected(ctx):
    ctx.llm.json_queue = [
        {"intent": "book_interview", "name": "Ram Sharma", "email": "ram@example.com", "date": "2000-01-01"}
    ]
    body = chat(ctx, "book interview ...")
    assert "in the past" in body["answer"] and "date" in body["answer"]
    assert ctx.client.get("/api/bookings").json() == []


def test_question_during_booking_is_answered_and_booking_is_kept(ctx):
    upload_office_doc(ctx)
    ctx.llm.json_queue = [{"intent": "book_interview", "name": "Ram Sharma"}, {"intent": "question"}]
    sid = chat(ctx, "book an interview, I'm Ram Sharma")["session_id"]
    body = chat(ctx, "Where is the office located?", sid)
    assert body["intent"] == "question" and body["answer"].startswith("FAKE ANSWER")
    assert "still booking" in body["answer"] and "email" in body["answer"]
    assert ctx.memory.get_booking_state(sid) == {"name": "Ram Sharma"}


def test_booking_can_be_cancelled(ctx):
    ctx.llm.json_queue = [{"intent": "book_interview"}, {"intent": "cancel_booking"}]
    sid = chat(ctx, "book an interview")["session_id"]
    body = chat(ctx, "never mind", sid)
    assert "cancelled" in body["answer"]
    assert ctx.memory.get_booking_state(sid) is None
    assert ctx.client.get("/api/bookings").json() == []


def test_health(ctx):
    assert ctx.client.get("/health").json() == {"status": "ok"}
