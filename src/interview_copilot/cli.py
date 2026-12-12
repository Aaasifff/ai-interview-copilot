"""Interview practice in the terminal."""

import argparse

from .service import InterviewService


def main() -> None:
    service = InterviewService()
    parser = argparse.ArgumentParser(description="Practise an interview in the terminal.")
    parser.add_argument("--role", choices=list(service.roles), default=next(iter(service.roles)))
    parser.add_argument("--questions", type=int, default=3, choices=range(1, 8))
    args = parser.parse_args()

    session = service.new_session_id()
    list(service.start(session, args.role, args.questions))
    shown = 0
    print("Type your answer, or /hint or /skip.")
    while (view := service.view(session))["status"] == "waiting":
        for result in view.get("results", [])[shown:]:
            print(f"\n[{result['score']}/10] {result['feedback']}")
            shown += 1
        print(f"\nHint: {view['hint']}" if view["hint"] else f"\n> {view['prompt']}")
        text = input("  ").strip()
        if text in ("/hint", "/skip"):
            list(service.reply(session, text[1:]))
        elif text:
            list(service.reply(session, "answer", text))
    for result in view["results"][shown:]:
        print(f"\n[{result['score']}/10] {result['feedback']}")
    print(f"\nAverage: {view['report']['average']}/10\n{view['report']['plan']}")
    service.close()


if __name__ == "__main__":
    main()
