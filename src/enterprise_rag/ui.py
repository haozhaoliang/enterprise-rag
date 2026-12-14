"""Streamlit workspace sharing the same KnowledgeBase service as CLI and API."""

from pathlib import Path

import streamlit as st
from pydantic import ValidationError

from enterprise_rag.config import RagError
from enterprise_rag.rag import KnowledgeBase
from enterprise_rag.runtime import create_knowledge_base, settings_from_environment
from enterprise_rag.schemas import QueryRequest


def main() -> None:
    st.set_page_config(
        page_title="Enterprise RAG | Knowledge Workspace", page_icon="📚", layout="wide"
    )
    if "kb" not in st.session_state:
        try:
            st.session_state.kb = create_knowledge_base(settings_from_environment())
        except RagError as exc:
            st.error(f"{exc.code}: {exc.message}")
            st.stop()
    kb: KnowledgeBase = st.session_state.kb
    st.caption("ENTERPRISE RAG  /  KNOWLEDGE WORKSPACE")
    st.title("Answers with traceable evidence")
    st.write("Explore your documents, compare retrieval strategies, and inspect every source.")
    with st.sidebar:
        st.header("Workspace")
        if kb.settings.mode == "online":
            st.success("ONLINE · real embeddings and grounded generation")
            st.caption("Credentials are read from explicit ENTERPRISE_RAG_* variables.")
        else:
            st.info("OFFLINE · deterministic simulation\n\nNo model API or credentials required.")
        st.subheader("Documents")
        uploads = st.file_uploader(
            "Upload documents",
            type=["txt", "md", "pdf", "docx", "xlsx", "pptx"],
            accept_multiple_files=True,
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
        if st.button(
            "Add or replace uploads",
            disabled=not uploads or kb.snapshot is None,
            width="stretch",
        ):
            try:
                with st.spinner("Updating changed documents and reusing unchanged vectors…"):
                    kb.update_documents([(file.name, file.getvalue()) for file in uploads], [])
                st.session_state.pop("answer", None)
                st.success("Documents added or replaced.")
            except (RagError, OSError) as exc:
                st.error(
                    exc.message if isinstance(exc, RagError) else "Could not access the workspace"
                )
        aliases = sorted({alias for document in kb.documents() for alias in document.aliases})
        delete_names = st.multiselect("Documents to delete", aliases)
        if st.button(
            "Delete selected documents",
            disabled=not delete_names,
            width="stretch",
        ):
            try:
                with st.spinner("Deleting documents and rebuilding changed index rows…"):
                    kb.update_documents([], delete_names)
                st.session_state.pop("answer", None)
                st.success("Selected documents deleted.")
            except (RagError, OSError) as exc:
                st.error(
                    exc.message if isinstance(exc, RagError) else "Could not access the workspace"
                )
        st.subheader("Background ingestion")
        if st.button("Queue full rebuild", disabled=not uploads, width="stretch"):
            try:
                job = kb.submit_build([(file.name, file.getvalue()) for file in uploads])
                st.success(f"Queued job {job.job_id[:12]}")
            except RagError as exc:
                st.error(f"{exc.code}: {exc.message}")
        if st.button(
            "Queue incremental change",
            disabled=(not uploads and not delete_names) or kb.snapshot is None,
            width="stretch",
        ):
            try:
                job = kb.submit_update(
                    [(file.name, file.getvalue()) for file in uploads], delete_names
                )
                st.success(f"Queued job {job.job_id[:12]}")
            except RagError as exc:
                st.error(f"{exc.code}: {exc.message}")
        jobs = kb.ingestion_jobs()
        if jobs:
            st.dataframe(
                [
                    {
                        "Job": job.job_id[:12],
                        "Operation": job.operation,
                        "Status": job.status,
                        "Attempts": f"{job.attempts}/{job.max_attempts}",
                        "Error": job.error_code or "",
                    }
                    for job in jobs[:10]
                ],
                hide_index=True,
                width="stretch",
            )
            st.caption("Rerun the page to refresh background job status.")
        if st.button("Load sample knowledge base", width="stretch"):
            try:
                with st.spinner("Building the sample knowledge base…"):
                    kb.build(Path.cwd() / "examples" / "documents")
                st.session_state.pop("answer", None)
                st.success("Sample knowledge base ready.")
            except RagError as exc:
                st.error(f"{exc.code}: {exc.message}")
        st.caption(
            "Build replaces the corpus; incremental actions reuse unchanged vectors. "
            "OCR is used only when explicitly enabled."
        )
        strategy = st.selectbox(
            "Retrieval strategy",
            ["hybrid", "dense", "bm25"],
            help=(
                "Hybrid uses reciprocal rank fusion. Offline dense uses hashed lexical features."
            ),
        )
        top_k = st.slider("Maximum evidence chunks", 1, 5, 3)
        source_names = st.multiselect(
            "Restrict to documents",
            [document.source_name for document in kb.documents()],
            help="Leave empty to search every document.",
        )
    columns = st.columns(4)
    snapshot = kb.snapshot
    columns[0].metric("Status", "Ready" if snapshot else "No index")
    columns[1].metric("Documents", len(kb.documents()))
    columns[2].metric("Chunks", len(snapshot.chunks) if snapshot else 0)
    columns[3].metric("Mode", kb.settings.mode.title())
    if kb.settings.mode == "offline":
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
                        {
                            "question": question,
                            "top_k": top_k,
                            "strategy": strategy,
                            "filters": {"source_names": source_names},
                        }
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
