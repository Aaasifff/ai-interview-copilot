import pytest

from interview_copilot.service import InterviewService

ROLE = "python_developer"


def begin(service, questions=1):
    session = service.new_session_id()
    list(service.start(session, ROLE, questions))
    return session


def test_full_interview_is_scored_and_saved(service):
    session = begin(service, questions=2)
    assert service.view(session)["question"]["topic"] == "apis"  # the model's choice
    list(service.reply(session, "answer", "point 1, point 2 and point 3"))
    view = service.view(session)
    assert view["results"][0]["score"] == 10
    assert view["question"]["id"] != view["results"][0]["question_id"]
    list(service.reply(session, "skip"))
    view = service.view(session)
    assert view["status"] == "finished"
    assert view["report"]["average"] == 5

    # The next interview can see the saved scores.
    later = service.view(begin(service))
    assert {h["average"] for h in later["history"]} == {0, 10}


def test_partly_right_answer_gets_one_follow_up_that_adds_to_it(service):
    session = begin(service)
    list(service.reply(session, "answer", "point 1"))
    view = service.view(session)
    assert view["status"] == "waiting" and view["followed_up"]
    list(service.reply(session, "answer", "point 2"))
    view = service.view(session)
    assert view["status"] == "finished"
    assert view["results"][0]["score"] == 7


def test_skipping_the_follow_up_keeps_the_first_mark(service):
    session = begin(service)
    list(service.reply(session, "answer", "point 1"))
    list(service.reply(session, "skip"))
    assert service.view(session)["results"][0]["score"] == 3


def test_hint_returns_to_the_same_question(service):
    session = begin(service)
    before = service.view(session)["question"]
    list(service.reply(session, "hint"))
    view = service.view(session)
    assert view["hint"] and view["question"] == before and view["status"] == "waiting"


def test_bad_tool_arguments_from_the_model_fall_back(service, llm):
    llm.tool_args = {"topic": "cookery", "difficulty": "impossible"}
    assert service.view(begin(service))["question"]["topic"] == "python_core"


def test_a_failed_step_can_be_retried_without_losing_the_answer(service, llm):
    session = begin(service)
    llm.fail_next = True
    with pytest.raises(ConnectionError):
        list(service.reply(session, "answer", "point 1, point 2 and point 3"))
    assert service.view(session)["status"] == "stopped"
    list(service.retry(session))
    assert service.view(session)["results"][0]["score"] == 10


def test_interview_survives_a_restart(settings, llm):
    first = InterviewService(settings, llm)
    session = begin(first)
    first.close()
    second = InterviewService(settings, llm)
    assert second.view(session)["status"] == "waiting"
    list(second.reply(session, "answer", "point 1, point 2 and point 3"))
    assert second.view(session)["status"] == "finished"
    second.close()


def test_a_refresh_during_a_step_shows_it_as_running(service):
    session = service.new_session_id()
    steps = service.start(session, ROLE, 1)
    next(steps)  # the page stops listening here, but the interview carries on
    service._running.add(session)
    assert service.view(session)["status"] == "running"
    list(steps)
    service._running.discard(session)
    assert service.view(session)["status"] == "waiting"


def test_unknown_session_is_missing(service):
    assert service.view("nope")["status"] == "missing"
