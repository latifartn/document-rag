from rag_ocr.mcp_server import create_server


class FakeIngestion:
    def ingest_pdf(self, relative_path):
        return {"relative_path": relative_path, "status": "INDEXED"}


class FakeQuestions:
    def ask(self, question):
        return {"answer": f"Got: {question}", "refused": False, "citations": []}


def test_fastmcp_exposes_only_milestone_one_tools():
    server = create_server(FakeIngestion(), FakeQuestions())
    assert {key.removeprefix("tool:").removesuffix("@") for key in server._local_provider._components} == {
        "ingest_pdf", "ask_question"
    }


def test_fastmcp_tool_call_reaches_injected_service():
    server = create_server(FakeIngestion(), FakeQuestions())
    tool = server._local_provider._components["tool:ingest_pdf@"]
    result = tool.fn("manual.pdf")
    assert result == {"relative_path": "manual.pdf", "status": "INDEXED"}
