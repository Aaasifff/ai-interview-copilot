"""Streamlit screen for the interview."""

import time
from collections.abc import Iterator

import streamlit as st

from interview_copilot.config import Settings
from interview_copilot.service import InterviewService
from interview_copilot.speech import load_model, transcribe

# What to show while the step after each finished one is running.
NEXT_STEP = {
    "prepare": "Choosing a question…",
    "interviewer": "Fetching the question…",
    "wait_for_reply": "Thinking…",
    "evaluate": "Working out what comes next…",
    "record": "Moving on…",
}

st.set_page_config(page_title="AI Interview Copilot", page_icon="🎙️")


@st.cache_resource(show_spinner="Starting the interviewer…")
def get_service() -> InterviewService:
    return InterviewService()


@st.cache_resource(show_spinner="Loading speech recognition (the first time needs a download)…")
def get_whisper():
    return load_model(Settings().whisper_model)


def topic_name(topic: str) -> str:
    return {"rag": "RAG", "sql": "SQL", "apis": "APIs", "llm_fundamentals": "LLM basics"}.get(
        topic, topic.replace("_", " ").capitalize()
    )


def run(steps: Iterator[str], label: str) -> None:
    """Run the graph to its next pause, showing progress, then redraw the page."""
    with st.status(label) as status:
        try:
            for step in steps:
                status.update(label=NEXT_STEP.get(step, label))
        except Exception as error:
            st.session_state.error = f"{type(error).__name__}: {error}"
    st.rerun()


def show_result(number: int, result: dict) -> None:
    title = f"{number}. {topic_name(result['topic'])}: {result['score']}/10"
    with st.expander(title):
        st.markdown(f"**{result['question']}**")
        st.text(result["answer"] or "(skipped)")
        st.markdown(result["feedback"])
        st.markdown("**A strong answer covers:**")
        for point in result["points"]:
            st.markdown(f"{'✅' if point['covered'] else '⬜'} {point['point']}")


def start_page(service: InterviewService) -> None:
    st.write("Practise a junior tech interview. Answer by typing or speaking, and get feedback.")
    with st.form("start"):
        role = st.selectbox(
            "Role", list(service.roles), format_func=lambda r: service.roles[r]["title"]
        )
        total = st.slider("Number of questions", 1, 7, 3)
        started = st.form_submit_button("Start interview", type="primary")
    if started:
        session = service.new_session_id()
        st.query_params["session"] = session  # a refresh carries on with the same interview
        run(service.start(session, role, total), "Preparing your interview…")


def question_page(service: InterviewService, session: str, view: dict) -> None:
    done = len(view.get("results", []))
    kind = "Follow-up" if view["followed_up"] else view["question"]["difficulty"].capitalize()
    topic = topic_name(view["question"]["topic"])
    st.caption(f"Question {done + 1} of {view['total_questions']} · {topic} · {kind}")
    st.subheader(view["prompt"])
    if view["followed_up"]:
        st.caption(f"You were asked: {view['question']['question']}")
        st.caption(f"You said: {view['answer']}")
    if view["hint"]:
        st.info(view["hint"], icon="💡")

    # A new key for each prompt clears the boxes when the question changes.
    key = f"{session}-{done}-{view['followed_up']}"
    audio = st.audio_input("Record your answer, or type it below", key=f"audio-{key}")
    if audio and st.session_state.get(f"heard-{key}") != audio.file_id:
        with st.spinner("Writing down what you said…"):
            text = transcribe(get_whisper(), audio.getvalue())
        st.session_state[f"heard-{key}"] = audio.file_id
        st.session_state[f"text-{key}"] = text
        if not text:
            st.warning("I could not hear any speech in that recording. Please try again.")
    answer = st.text_area("Your answer (you can edit it)", key=f"text-{key}", height=160)

    submit, hint, skip = st.columns([2, 1, 1])
    if submit.button("Submit answer", type="primary", width="stretch"):
        if answer.strip():
            run(service.reply(session, "answer", answer), "Marking your answer…")
        st.warning("Please type or record an answer first.")
    if hint.button("Hint", width="stretch", disabled=bool(view["hint"])):
        run(service.reply(session, "hint"), "Thinking of a hint…")
    if skip.button("Skip", width="stretch"):
        run(service.reply(session, "skip"), "Moving on…")


def report_page(view: dict) -> None:
    st.subheader(f"Finished: {view['report']['average']}/10 on average")
    st.markdown("**What to practise next**")
    st.markdown(view["report"]["plan"])


def main() -> None:
    st.title("AI Interview Copilot")
    try:
        service = get_service()
    except Exception as error:
        st.error(f"The interviewer could not start. Is the MCP server running?\n\n{error}")
        st.stop()

    session = st.query_params.get("session")
    view = service.view(session) if session else {"status": "missing"}
    error = st.session_state.pop("error", None)
    if error:
        model = service.settings.llm_model
        st.error(f"That step failed. Check that the model `{model}` is available.\n\n{error}")

    if view["status"] == "missing":
        start_page(service)
        return
    if view["status"] == "running":  # the page was refreshed while the model was working
        st.info("Still working on it…")
        time.sleep(2)
        st.rerun()
    if view["status"] == "waiting":
        question_page(service, session, view)
    elif view["status"] == "finished":
        report_page(view)
    elif st.button("Try again", type="primary"):
        run(service.retry(session), "Trying again…")

    for number, result in enumerate(view.get("results", []), 1):
        show_result(number, result)
    if st.button("New interview"):
        st.query_params.clear()
        st.rerun()


main()
