"""Streamlit workspace sharing the same KnowledgeBase service as CLI and API."""

from pathlib import Path

import streamlit as st
from pydantic import ValidationError

from enterprise_rag.config import RagError, Settings
from enterprise_rag.rag import KnowledgeBase
from enterprise_rag.schemas import QueryRequest


def main() -> None:
    st.set_page_config(
        page_title="Enterprise RAG | Knowledge Workspace", page_icon="📚", layout="wide"
    )
    if "kb" not in st.session_state:
        try:
            st.session_state.kb = KnowledgeBase(Settings())
        except RagError as exc:
            st.error(f"{exc.code}: {exc.message}")
            st.stop()
    kb: KnowledgeBase = st.session_state.kb
    st.caption("ENTERPRISE RAG  /  KNOWLEDGE WORKSPACE")
    st.title("Answers with traceable evidence")
    st.write("Explore your documents, compare retrieval strategies, and inspect every source.")
    with st.sidebar:
        st.header("Workspace")
        st.info("OFFLINE · deterministic simulation\n\nNo model API or credentials required.")
        st.caption("Online adapters are contract-tested only. Live model calls are disabled.")
        st.subheader("Documents")
        uploads = st.file_uploader(
            "Upload documents", type=["txt", "md", "pdf"], accept_multiple_files=True
        )
        if st.button("Build from uploads", disabled=not uploads, width="stretch"):
            try:
                with st.spinner("Parsing documents and building the index…"):
                    kb.upload_and_build([(file.name, file.getvalue()) for file in uploads])
                st.session_state.pop("answer", None)
                st.success("Knowledge base replaced with uploaded documents.")
            except (RagError, OSError) as exc:
                st.error(
                    exc.message if isinstance(exc, RagError) else "Could not access the workspace"
                )
        if st.button("Load sample knowledge base", width="stretch"):
            try:
                with st.spinner("Building the sample knowledge base…"):
                    kb.build(Path.cwd() / "examples" / "documents")
                st.session_state.pop("answer", None)
                st.success("Sample knowledge base ready.")
            except RagError as exc:
                st.error(f"{exc.code}: {exc.message}")
        st.caption(
            "Build replaces the active corpus. TXT/MD and text-layer PDF only; 10 MiB per file."
        )
        strategy = st.selectbox(
            "Retrieval strategy",
            ["hybrid", "dense", "bm25"],
            help=(
                "Hybrid uses reciprocal rank fusion. Offline dense uses hashed lexical features."
            ),
        )
        top_k = st.slider("Maximum evidence chunks", 1, 5, 3)
    columns = st.columns(4)
    snapshot = kb.snapshot
    columns[0].metric("Status", "Ready" if snapshot else "No index")
    columns[1].metric("Documents", len(kb.documents()))
    columns[2].metric("Chunks", len(snapshot.chunks) if snapshot else 0)
    columns[3].metric("Mode", "Offline")
    st.warning(
        "Simulation: retrieval uses lexical hash features; answers are evidence excerpts, "
        "not LLM-generated reasoning."
    )
    with st.expander("Document library", expanded=False):
        st.dataframe(
            [
                {
                    "Document": d.source_name,
                    "Pages / units": d.pages,
                    "Type": d.media_type,
                    "Warnings": "; ".join(d.warnings),
                }
                for d in kb.documents()
            ],
            width="stretch",
            hide_index=True,
        )
    st.subheader("Ask your knowledge base")
    with st.form("query"):
        question = st.text_input(
            "Question", value="What is the equipment return deadline?", max_chars=1000
        )
        submitted = st.form_submit_button("Find answer", type="primary", disabled=snapshot is None)
    if submitted:
        try:
            with st.spinner("Retrieving evidence…"):
                st.session_state.answer = kb.query(
                    QueryRequest.model_validate(
                        {"question": question, "top_k": top_k, "strategy": strategy}
                    )
                )
        except (RagError, ValidationError) as exc:
            st.error(exc.message if isinstance(exc, RagError) else "Please enter a valid question")
    if "answer" in st.session_state:
        answer = st.session_state.answer
        left, right = st.columns([3, 2])
        with left:
            st.subheader("Answer")
            st.caption(
                f"{answer.status} · {answer.timings_ms['total']:.1f} ms · {answer.mode.upper()}"
            )
            st.text(answer.answer)
            for warning in answer.warnings:
                if not warning.startswith("OFFLINE_SIMULATION"):
                    st.warning(warning)
            st.subheader("Retrieved evidence")
            st.dataframe(
                [
                    {
                        "Rank": h.rank,
                        "Chunk": h.chunk_id[:12],
                        "Score": round(h.score, 5),
                        "Score type": h.score_kind,
                    }
                    for h in answer.hits
                ],
                hide_index=True,
                width="stretch",
            )
        with right:
            st.subheader("Sources & citations")
            for citation in answer.citations:
                location = (
                    f"Page {citation.page_number}"
                    if citation.page_number
                    else f"Lines {citation.line_start}–{citation.line_end}"
                )
                with st.container(border=True):
                    st.text(citation.source_name)
                    st.caption(location + " · " + citation.chunk_id[:12])
                    st.text(
                        citation.quote + (" … [excerpt truncated]" if citation.truncated else "")
                    )
            if not answer.citations:
                st.caption(
                    "No supporting evidence. Try a question covered by the document library."
                )
    st.caption(
        "Local demo · one knowledge base · text-layer documents · transparent retrieval scores"
    )


if __name__ == "__main__":
    main()
