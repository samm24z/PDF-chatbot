import logging
import sqlite3
from html import escape
from pathlib import Path

import streamlit as st

from evidence_ai.container import build_services
from evidence_ai.errors import EvidenceAIError
from evidence_ai.schemas import (
    ChatRequest,
    ConsistencyAnalysisRequest,
    DocumentStatus,
    EvaluationDataset,
    EvaluationRunRequest,
    ProcessingStage,
    ProcessingStepRecord,
    ProcessingStepStatus,
    QuizAttemptRequest,
    ResearchMode,
    ResearchModeRequest,
)
from evidence_ai.services.exports import markdown_to_pdf, markdown_with_citations
from evidence_ai.ui.components import (
    copy_button,
    metric_card,
    render_brand,
    section_label,
    status_pill,
)
from htmlTemplates import css

logger = logging.getLogger(__name__)

SUGGESTED_QUESTIONS = (
    "Summarize the key findings",
    "What evidence supports the main conclusion?",
    "Which topics need further investigation?",
)


@st.cache_resource
def get_services():
    return build_services()


def main() -> None:
    st.set_page_config(
        page_title="EVIDENCE AI | Research Workspace",
        page_icon=":books:",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(css, unsafe_allow_html=True)
    try:
        services = get_services()
        documents = services.documents.list_documents()
        conversations = services.conversations.list_recent()
        saved_answers = services.conversations.list_saved_answers()
    except (EvidenceAIError, OSError, sqlite3.Error, ValueError) as exc:
        logger.exception("Could not initialize EVIDENCE AI")
        st.error("Could not initialize EVIDENCE AI. Check application logs for details.")
        st.stop()

    _initialize_state(documents)
    pending_question = st.session_state.pop("pending_question", None)
    _render_sidebar(services, documents, conversations, saved_answers)

    regeneration_id = st.session_state.pop("regenerate_message_id", None)
    if regeneration_id:
        _regenerate_answer(services, regeneration_id)
        st.rerun()

    if st.session_state.active_view == "dashboard":
        _render_dashboard(services, documents, conversations)
    else:
        _render_workspace(
            services,
            documents,
            conversations,
            pending_question=pending_question,
        )


def _initialize_state(documents) -> None:
    if "conversation_id" not in st.session_state:
        st.session_state.conversation_id = None
    if "active_view" not in st.session_state:
        st.session_state.active_view = "dashboard"
    if "show_evidence_panel" not in st.session_state:
        st.session_state.show_evidence_panel = True
    if "grounding_by_message" not in st.session_state:
        st.session_state.grounding_by_message = {}
    if "feedback_by_message" not in st.session_state:
        st.session_state.feedback_by_message = {}
    if "upload_epoch" not in st.session_state:
        st.session_state.upload_epoch = 0
    if "show_comparison" not in st.session_state:
        st.session_state.show_comparison = False

    ready_ids = [
        document.id
        for document in documents
        if document.status == DocumentStatus.READY
    ]
    if "selected_document_ids" not in st.session_state:
        st.session_state.selected_document_ids = ready_ids
    else:
        st.session_state.selected_document_ids = [
            document_id
            for document_id in st.session_state.selected_document_ids
            if document_id in ready_ids
        ]


def _render_sidebar(services, documents, conversations, saved_answers) -> None:
    with st.sidebar:
        render_brand()
        st.markdown(
            '<div class="topline-meta">LOCAL RESEARCH WORKSPACE</div>',
            unsafe_allow_html=True,
        )
        st.write("")

        if st.button("+  New workspace", key="new-workspace", use_container_width=True):
            st.session_state.conversation_id = services.chat.create_conversation()
            st.session_state.active_view = "workspace"
            st.rerun()

        nav_dashboard, nav_workspace = st.columns(2)
        with nav_dashboard:
            if st.button(
                "Overview",
                key="nav-overview",
                type="primary" if st.session_state.active_view == "dashboard" else "secondary",
                use_container_width=True,
            ):
                st.session_state.active_view = "dashboard"
                st.rerun()
        with nav_workspace:
            if st.button(
                "Workspace",
                key="nav-workspace",
                type="primary" if st.session_state.active_view == "workspace" else "secondary",
                use_container_width=True,
            ):
                _ensure_workspace(services)
                st.session_state.active_view = "workspace"
                st.rerun()

        section_label("Document library", str(len(documents)))
        document_search = st.text_input(
            "Search documents",
            placeholder="Find a source...",
            label_visibility="collapsed",
            key="document-search",
        ).casefold()
        section_label("Collections")
        ready_documents = [
            document
            for document in documents
            if document.status == DocumentStatus.READY
        ]
        if st.button(
            f"All documents  ·  {len(ready_documents)}",
            key="collection-all-documents",
            use_container_width=True,
        ):
            _ensure_workspace(services)
            st.session_state.selected_document_ids = [
                document.id for document in ready_documents
            ]
            st.session_state.active_view = "workspace"
            st.rerun()
        for document in documents:
            if document_search and document_search not in document.filename.casefold():
                continue
            selected = document.id in st.session_state.selected_document_ids
            marker = "[x]" if selected else "[ ]"
            if st.button(
                f"{marker}  {document.filename}",
                key=f"library-{document.id}",
                help=(
                    f"{document.page_count} pages · "
                    f"{document.status.value.replace('_', ' ')}"
                ),
                use_container_width=True,
            ):
                selected_ids = set(st.session_state.selected_document_ids)
                if selected:
                    selected_ids.discard(document.id)
                elif document.status == DocumentStatus.READY:
                    selected_ids.add(document.id)
                st.session_state.selected_document_ids = [
                    item.id for item in ready_documents if item.id in selected_ids
                ]
                _ensure_workspace(services)
                st.session_state.active_view = "workspace"
                st.rerun()
            st.caption(
                f"{document.page_count} pages · "
                f"{document.status.value.replace('_', ' ')}"
            )

        section_label("Recent workspaces")
        if conversations:
            for conversation in conversations[:3]:
                if st.button(
                    _truncate(conversation.title, 28),
                    key=f"recent-workspace-{conversation.id}",
                    help=conversation.title,
                    use_container_width=True,
                ):
                    st.session_state.conversation_id = conversation.id
                    st.session_state.active_view = "workspace"
                    st.rerun()
        else:
            st.caption("Your research sessions will appear here.")

        with st.expander("Saved conversations", expanded=False):
            if conversations:
                for conversation in conversations:
                    if st.button(
                        _truncate(conversation.title, 35),
                        key=f"saved-conversation-{conversation.id}",
                        help=conversation.title,
                        use_container_width=True,
                    ):
                        st.session_state.conversation_id = conversation.id
                        st.session_state.active_view = "workspace"
                        st.rerun()
            else:
                st.caption("Conversations are saved automatically.")

        with st.expander(f"Saved answers · {len(saved_answers)}", expanded=False):
            if saved_answers:
                for index, saved in enumerate(saved_answers):
                    st.markdown(f"**{escape(saved.question)}**")
                    st.caption(_truncate(saved.answer, 180))
                    if st.button(
                        "Open conversation",
                        key=f"open-saved-answer-{saved.message_id}",
                    ):
                        st.session_state.conversation_id = saved.conversation_id
                        st.session_state.active_view = "workspace"
                        st.rerun()
                    if index < len(saved_answers) - 1:
                        st.markdown('<hr class="soft-divider">', unsafe_allow_html=True)
            else:
                st.caption("Save an answer to keep it close at hand.")

        with st.expander("Settings", expanded=False):
            st.caption(f"Data directory · `{services.settings.data_dir}`")
            st.caption(f"Upload limit · {services.settings.max_upload_size_mb} MB")
            st.caption(
                "OCR · "
                + ("Enabled" if services.settings.ocr_enabled else "Off")
            )
            st.caption("Local inference · streaming is not available for this model.")


def _render_dashboard(services, documents, conversations) -> None:
    snapshot = services.analytics.snapshot()
    ready_documents = [
        document
        for document in documents
        if document.status == DocumentStatus.READY
    ]
    total_pages = sum(document.page_count for document in ready_documents)
    st.markdown('<div class="subtle-glow">', unsafe_allow_html=True)
    st.markdown('<div class="eyebrow">YOUR RESEARCH DESK</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-heading">Good to see you.</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-subtitle">A focused workspace for exploring documents, '
        'testing ideas, and tracing every answer back to its source.</div>',
        unsafe_allow_html=True,
    )
    st.markdown("</div>", unsafe_allow_html=True)

    metric_columns = st.columns(4)
    metrics = [
        ("Documents", snapshot.document_count, "In your library", "01"),
        ("Pages analyzed", total_pages, "Ready for retrieval", "02"),
        ("Conversations", snapshot.conversation_count, "Saved automatically", "03"),
        ("Indexed passages", snapshot.chunk_count, "Searchable evidence", "04"),
    ]
    for column, metric in zip(metric_columns, metrics):
        with column:
            metric_card(*metric)

    st.write("")
    upload_column, workspaces_column = st.columns([1.18, 0.82], gap="large")
    with upload_column:
        section_label(
            "Add to your library",
            f"PDF · up to {services.settings.max_upload_size_mb} MB",
        )
        st.markdown(
            '<div class="surface-card"><strong>Bring your sources in.</strong><br>'
            '<span class="document-row-meta">Drop research papers, reports, contracts, '
            'or notes here. Processing keeps page-level provenance intact.</span></div>',
            unsafe_allow_html=True,
        )
        _render_upload_controls(services, "dashboard")

    with workspaces_column:
        section_label("Recent workspaces", "Continue where you left off")
        if conversations:
            for conversation in conversations[:4]:
                with st.container(border=True):
                    st.markdown(f"**{escape(_truncate(conversation.title, 56))}**")
                    st.caption(
                        f"Updated {_format_datetime(conversation.last_activity)}"
                    )
                    if st.button(
                        "Open workspace",
                        key=f"dashboard-open-{conversation.id}",
                        use_container_width=True,
                    ):
                        st.session_state.conversation_id = conversation.id
                        st.session_state.active_view = "workspace"
                        st.rerun()
        else:
            _empty_state(
                "No research sessions yet",
                "Start a new workspace to ask evidence-grounded questions.",
            )

    st.write("")
    docs_column, insights_column = st.columns([1.12, 0.88], gap="large")
    with docs_column:
        section_label("Recent documents", f"{len(documents)} in library")
        if documents:
            for document in documents[:6]:
                _render_document_row(document)
                if st.button(
                    "Inspect source",
                    key=f"inspect-document-{document.id}",
                    use_container_width=True,
                ):
                    if document.status == DocumentStatus.READY:
                        st.session_state.selected_document_ids = [document.id]
                    st.session_state.active_view = "workspace"
                    st.rerun()
        else:
            _empty_state(
                "Your source library is ready",
                "Upload a PDF to extract pages, structure, and searchable evidence.",
            )

    with insights_column:
        section_label("Recent insights")
        insights = _recent_insights(services, conversations)
        if insights:
            for insight in insights[:3]:
                st.markdown(
                    f"""
                    <div class="evidence-card">
                      <div class="evidence-card-title">{escape(insight['question'])}</div>
                      <div class="evidence-card-meta">{escape(insight['sources'])}</div>
                      <div class="evidence-card-quote">{escape(insight['answer'])}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        else:
            _empty_state(
                "Insights appear as you work",
                "Answers and their supporting passages stay attached to each conversation.",
            )

    section_label("Suggested actions")
    action_columns = st.columns(3)
    actions = [
        ("Ask across your sources", "workspace"),
        ("Review document metadata", "library"),
        ("Compare two documents", "compare"),
    ]
    for column, (label, action) in zip(action_columns, actions):
        with column:
            if st.button(label, key=f"dashboard-action-{action}", use_container_width=True):
                if action == "workspace":
                    _ensure_workspace(services)
                    st.session_state.active_view = "workspace"
                    st.rerun()
                elif action == "library":
                    _ensure_workspace(services)
                    st.session_state.active_view = "workspace"
                    st.rerun()
                else:
                    st.session_state.show_comparison = True
                    st.rerun()
    if st.session_state.show_comparison:
        section_label("Compare documents")
        if st.button("Close comparison", key="close-comparison"):
            st.session_state.show_comparison = False
            st.rerun()
        _render_comparison(services, ready_documents)
    _render_evaluation_dashboard(services, ready_documents)


def _render_evaluation_dashboard(services, ready_documents) -> None:
    section_label("RAG evaluation", "Measured from actual runs")
    with st.expander("Open evaluation dashboard", expanded=False):
        dataset_upload = st.file_uploader(
            "Evaluation dataset (JSON)",
            type=["json"],
            key="evaluation-dataset-upload",
            help=(
                "Upload a dataset matching the documented schema, or use the "
                "included local demo dataset."
            ),
        )
        try:
            if dataset_upload is not None:
                dataset = EvaluationDataset.model_validate_json(
                    dataset_upload.getvalue()
                )
                dataset_source = dataset_upload.name
            else:
                dataset_path = (
                    Path(__file__).parent
                    / "evaluation"
                    / "example_dataset.json"
                )
                dataset = EvaluationDataset.model_validate_json(
                    dataset_path.read_text(encoding="utf-8")
                )
                dataset_source = "Included example dataset"
        except (OSError, ValueError) as exc:
            st.error("Could not load the evaluation dataset. Check the file format and retry.")
            return

        st.caption(
            f"{dataset.name} · v{dataset.version} · {len(dataset.cases)} cases · "
            f"{dataset_source}"
        )
        labels = {
            f"{document.filename} · {document.id[:8]}": document.id
            for document in ready_documents[:50]
        }
        selected_labels = st.multiselect(
            "Documents to evaluate against",
            options=list(labels),
            default=list(labels),
            key="evaluation-document-selection",
            help="Expected source references in cases match selected document filenames or IDs.",
        )
        control_columns = st.columns([1, 1, 1, 2])
        with control_columns[0]:
            top_k = st.number_input(
                "Retrieval K",
                min_value=1,
                max_value=50,
                value=min(5, max(1, services.settings.retrieval_top_k)),
                key="evaluation-top-k",
            )
        with control_columns[1]:
            include_generation = st.checkbox(
                "Generate answers",
                value=True,
                key="evaluation-include-generation",
                help="Disable for faster retrieval-only regression tests.",
            )
        with control_columns[2]:
            rerank = st.checkbox(
                "Use reranking",
                value=services.settings.retrieval_reranking_enabled,
                key="evaluation-rerank",
            )
        with control_columns[3]:
            st.caption(
                "Local reference/lexical metrics only. No paid API or LLM judge is used."
            )
        if st.button(
            "Run evaluation",
            key="run-rag-evaluation",
            disabled=not selected_labels,
            type="primary",
        ):
            request = EvaluationRunRequest(
                dataset=dataset,
                document_ids=[labels[label] for label in selected_labels],
                top_k=int(top_k),
                include_generation=include_generation,
                rerank=rerank,
            )
            try:
                with st.spinner("Running the selected evaluation cases..."):
                    run = services.evaluation.run(request)
                st.session_state.evaluation_run_id = run.run_id
                st.rerun()
            except (EvidenceAIError, OSError, sqlite3.Error, ValueError) as exc:
                logger.exception("RAG evaluation run failed")
                st.error("Evaluation failed. Check application logs for details.")

        runs = services.evaluation.list_runs()
        current_run_id = st.session_state.get("evaluation_run_id")
        current_run = services.evaluation.get_run(current_run_id) if current_run_id else None
        if current_run is None and runs:
            current_run = runs[0]
        if current_run is None:
            st.info("Run the dataset to produce measured metrics and a regression baseline.")
            return

        passed_count = len(current_run.case_results) - len(current_run.failed_case_ids)
        metric_columns = st.columns(4)
        summary_metrics = [
            ("Overall RAG score", current_run.metrics.overall_rag_score),
            ("Recall@K", current_run.metrics.recall_at_k),
            ("Faithfulness", current_run.metrics.faithfulness),
            ("Citation accuracy", current_run.metrics.citation_accuracy),
        ]
        for column, (label, value) in zip(metric_columns, summary_metrics):
            with column:
                st.metric(label, _format_evaluation_score(value))

        latency_columns = st.columns(4)
        latency_columns[0].metric(
            "Precision@K",
            _format_evaluation_score(current_run.metrics.precision_at_k),
        )
        latency_columns[1].metric(
            "MRR",
            _format_evaluation_score(current_run.metrics.mean_reciprocal_rank),
        )
        latency_columns[2].metric(
            "Avg. retrieval latency",
            f"{current_run.average_retrieval_latency_ms:.1f} ms",
        )
        latency_columns[3].metric(
            "Avg. response latency",
            f"{current_run.average_response_latency_ms:.1f} ms",
        )
        quality_columns = st.columns(6)
        quality_metrics = [
            ("Hit Rate@K", current_run.metrics.hit_rate_at_k),
            ("Retrieval relevance", current_run.metrics.retrieval_relevance),
            ("Answer relevance", current_run.metrics.answer_relevance),
            ("Citation coverage", current_run.metrics.citation_coverage),
            ("Groundedness", current_run.metrics.groundedness),
            ("Context relevance", current_run.metrics.context_relevance),
        ]
        for column, (label, value) in zip(quality_columns, quality_metrics):
            with column:
                st.metric(label, _format_evaluation_score(value))
        st.caption(
            f"Run {current_run.run_id[:8]} · {passed_count}/"
            f"{len(current_run.case_results)} cases passed · "
            f"{'generation enabled' if current_run.generation_included else 'retrieval only'}"
        )
        st.caption(
            f"Unsupported claims across run: {current_run.metrics.unsupported_claims}"
        )
        st.caption(
            "Token usage: unavailable from the current local generation adapter."
            if current_run.token_usage is None
            else f"Token usage: {current_run.token_usage}"
        )
        for note in current_run.evaluation_notes:
            st.caption(note)

        if current_run.category_results:
            st.markdown("**Performance by question category**")
            st.dataframe(
                [
                    {
                        "Category": result.category.replace("_", " ").title(),
                        "Cases": result.case_count,
                        "Passed": result.passed_count,
                        "Failed": result.failed_count,
                        "Average RAG score": _format_evaluation_score(
                            result.average_rag_score
                        ),
                    }
                    for result in current_run.category_results
                ],
                hide_index=True,
                use_container_width=True,
            )

        if current_run.failed_case_ids:
            with st.expander(
                f"Failed test cases · {len(current_run.failed_case_ids)}",
                expanded=True,
            ):
                for result in current_run.case_results:
                    if result.passed:
                        continue
                    st.markdown(
                        f"**{escape(result.case_id)}** · "
                        f"{escape(result.category.replace('_', ' '))}"
                    )
                    st.write(result.question)
                    st.caption(f"Expected answer: {result.expected_answer}")
                    if result.error:
                        st.warning(result.error)
                    elif result.answer:
                        st.caption(
                            "Review retrieved evidence, citations, and claim support; "
                            "the case did not satisfy its evaluation checks."
                        )
                    if result.answer:
                        st.markdown(f"> {escape(result.answer)}")
                    if result.citations:
                        st.caption(
                            "Citations: "
                            + "; ".join(
                                f"{citation.filename} · page {citation.page_number}"
                                for citation in result.citations
                            )
                        )
                    st.caption(
                        f"Recall@K {_format_evaluation_score(result.metrics.recall_at_k)} · "
                        f"Faithfulness {_format_evaluation_score(result.metrics.faithfulness)} · "
                        f"Unsupported claims {result.metrics.unsupported_claims}"
                    )

        previous_runs = [
            run for run in runs if run.run_id != current_run.run_id
        ]
        if previous_runs:
            baseline_labels = {
                f"{run.created_at.strftime('%Y-%m-%d %H:%M:%S')} · "
                f"{run.dataset_name} · {run.run_id[:8]}": run.run_id
                for run in previous_runs
            }
            baseline_label = st.selectbox(
                "Compare with previous run",
                options=list(baseline_labels),
                key="evaluation-baseline-run",
            )
            baseline_id = baseline_labels[baseline_label]
            try:
                comparison = services.evaluation.compare_runs(
                    current_run.run_id,
                    baseline_id,
                )
                st.markdown("**Regression comparison · current minus baseline**")
                for note in comparison.comparison_notes:
                    st.warning(note)
                comparison_fields = (
                    "overall_rag_score",
                    "recall_at_k",
                    "precision_at_k",
                    "mean_reciprocal_rank",
                    "faithfulness",
                    "citation_accuracy",
                    "citation_coverage",
                    "groundedness",
                )
                st.dataframe(
                    [
                        {
                            "Metric": field.replace("_", " ").title(),
                            "Baseline": _format_evaluation_score(
                                getattr(comparison.baseline.metrics, field)
                            ),
                            "Current": _format_evaluation_score(
                                getattr(comparison.current.metrics, field)
                            ),
                            "Delta": _format_evaluation_delta(
                                comparison.metric_deltas[field]
                            ),
                        }
                        for field in comparison_fields
                    ],
                    hide_index=True,
                    use_container_width=True,
                )
            except ValueError as exc:
                st.error("Could not compare evaluation runs. Check application logs for details.")


def _format_evaluation_score(value: float | None) -> str:
    return "N/A" if value is None else f"{value:.3f}"


def _format_evaluation_delta(value: float | None) -> str:
    return "N/A" if value is None else f"{value:+.3f}"


def _render_workspace(
    services,
    documents,
    conversations,
    pending_question: str | None = None,
) -> None:
    _ensure_workspace(services)
    current_summary = next(
        (
            conversation
            for conversation in conversations
            if conversation.id == st.session_state.conversation_id
        ),
        None,
    )
    title = (
        current_summary.title
        if current_summary and current_summary.title != "New research workspace"
        else "Untitled research workspace"
    )
    messages = services.database.get_messages(st.session_state.conversation_id)
    latest_assistant = next(
        (message for message in reversed(messages) if message.role == "assistant"),
        None,
    )
    citations = (
        services.database.get_message_citations(latest_assistant.id)
        if latest_assistant
        else []
    )
    selected_documents = [
        document
        for document in documents
        if document.id in st.session_state.selected_document_ids
    ]
    header_left, mode_column, header_actions = st.columns([2.7, 1.4, 2.2])
    with header_left:
        st.markdown('<div class="eyebrow">ACTIVE WORKSPACE</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="page-heading">{escape(_truncate(title, 58))}</div>',
            unsafe_allow_html=True,
        )
    with mode_column:
        mode_values = [mode.value for mode in ResearchMode]
        selected_mode = ResearchMode(
            st.selectbox(
                "Research mode",
                options=mode_values,
                format_func=lambda value: value.replace("_", " ").title(),
                key="research-mode-selector",
            )
        )
    with header_actions:
        action_col, export_col = st.columns([1, 1.4])
        with action_col:
            panel_action = (
                "Hide evidence" if st.session_state.show_evidence_panel else "Show evidence"
            )
            if st.button(
                panel_action,
                key="toggle-evidence-panel",
                use_container_width=True,
            ):
                st.session_state.show_evidence_panel = (
                    not st.session_state.show_evidence_panel
                )
                st.rerun()
        with export_col:
            st.download_button(
                "Export conversation",
                data=_export_conversation(messages, services),
                file_name="evidence-ai-conversation.md",
                mime="text/markdown",
                disabled=not messages,
                use_container_width=True,
                key="export-conversation",
            )

    st.markdown(
        _context_strip(selected_documents),
        unsafe_allow_html=True,
    )
    columns = (
        st.columns([2.15, 0.95], gap="large")
        if st.session_state.show_evidence_panel
        else [st.container()]
    )
    chat_column = columns[0]
    with chat_column:
        if not messages:
            st.markdown(
                """
                <div class="empty-state">
                  <div class="eyebrow">ASK WITH EVIDENCE</div>
                  <div class="empty-state-title">What would you like to understand?</div>
                  <div class="empty-state-copy">Every response is checked against the selected sources.
                  Follow-up questions retrieve fresh evidence.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        for message in messages:
            with st.chat_message(message.role):
                if message.role == "assistant":
                    message_citations = services.database.get_message_citations(message.id)
                    st.markdown(
                        _answer_with_links(message.content, message_citations)
                    )
                    _render_evidence_trail(message.mode_payload.get("evidence_trail"))
                    _render_mode_output(message, message_citations, services)
                    grounding = st.session_state.grounding_by_message.get(message.id)
                    if grounding:
                        st.caption(
                            f"Grounding confidence: {grounding[0]} (heuristic) · "
                            f"Evidence coverage: {grounding[1]}"
                        )
                    if latest_assistant and message.id == latest_assistant.id:
                        _render_answer_actions(
                            message,
                            services,
                        )
                else:
                    st.markdown(message.content)

        if len(messages) == 0:
            _render_suggestions()
        elif latest_assistant:
            _render_suggestions(compact=True)

        _render_upload_controls(services, "workspace")

        question = pending_question or st.chat_input(
            _mode_placeholder(selected_mode),
            key=f"chat-input-{st.session_state.conversation_id}",
            max_chars=10000,
        )
        if question:
            if not selected_documents:
                st.warning("Select at least one processed document from the library.")
            elif (
                selected_mode == ResearchMode.COMPARE_DOCUMENTS
                and len(selected_documents) < 2
            ):
                st.warning("Select at least two processed documents to compare.")
            else:
                _submit_question(
                    services,
                    question,
                    selected_documents,
                    selected_mode,
                )

    if st.session_state.show_evidence_panel:
        with columns[1]:
            _render_intelligence_panel(
                services,
                selected_documents,
                citations,
                latest_assistant,
            )


def _render_upload_controls(services, key_prefix: str) -> None:
    epoch = st.session_state.upload_epoch
    uploader_key = f"upload-{key_prefix}-{epoch}"
    with st.expander("Add documents", expanded=key_prefix == "dashboard"):
        uploaded_files = st.file_uploader(
            "Drop PDF files here or browse",
            type=["pdf"],
            accept_multiple_files=True,
            key=uploader_key,
            help="Multiple PDFs are processed independently; an invalid file will not stop the rest.",
        )
        if st.button(
            "Process PDFs",
            key=f"process-{key_prefix}-{epoch}",
            type="primary",
            disabled=not uploaded_files,
            use_container_width=True,
        ):
            for uploaded_file in uploaded_files or []:
                st.markdown(f"**{escape(uploaded_file.name)}**")
                progress = st.progress(0, text="Preparing document...")
                detail = st.empty()

                def report_progress(step: ProcessingStepRecord) -> None:
                    stages = list(ProcessingStage)
                    stage_number = stages.index(step.stage) + 1
                    terminal = step.status in {
                        ProcessingStepStatus.COMPLETED,
                        ProcessingStepStatus.SKIPPED,
                        ProcessingStepStatus.FAILED,
                    }
                    fraction = (
                        stage_number if terminal else stage_number - 1 + 0.25
                    ) / len(stages)
                    progress.progress(
                        min(100, int(fraction * 100)),
                        text=(
                            f"{step.stage.value.replace('_', ' ').title()} · "
                            f"{step.status.value.replace('_', ' ')}"
                        ),
                    )
                    if step.error:
                        detail.error(step.error)
                    elif step.details:
                        detail.caption(str(step.details))

                try:
                    document = services.documents.ingest(
                        uploaded_file.name,
                        uploaded_file.getvalue(),
                        uploaded_file.type,
                        progress_callback=report_progress,
                    )
                    progress.progress(
                        100,
                        text=f"Indexed {document.page_count} pages · {document.chunk_count} passages",
                    )
                    detail.success(
                        f"{document.filename} · {document.document_type.replace('_', ' ')} · "
                        f"OCR {document.ocr_status} · "
                        f"{document.processing_duration_seconds or 0:.1f}s"
                    )
                except (EvidenceAIError, OSError, sqlite3.Error, ValueError) as exc:
                    logger.exception("Could not process uploaded file %s", uploaded_file.name)
                    detail.error("This PDF could not be processed. Check the file and retry.")
            st.session_state.upload_epoch += 1
            st.rerun()


def _mode_placeholder(mode: ResearchMode) -> str:
    prompts = {
        ResearchMode.ASK_ANYTHING: "Ask about your selected documents...",
        ResearchMode.DEEP_RESEARCH: "What should I investigate across these documents?",
        ResearchMode.COMPARE_DOCUMENTS: "What would you like to compare?",
        ResearchMode.STUDY_MODE: "Choose a topic to turn into study materials...",
        ResearchMode.EXECUTIVE_BRIEF: "What should the executive brief focus on?",
        ResearchMode.EXPLAIN_SIMPLY: "Which concept should I explain simply?",
        ResearchMode.DATA_EXTRACTION: "What dates, names, requirements, or amounts should I extract?",
    }
    return prompts[mode]


def _render_evidence_trail(raw_trail: dict | None) -> None:
    if not raw_trail or not raw_trail.get("stages"):
        return
    stages = raw_trail["stages"]
    labels = [stage.get("title", "Stage") for stage in stages]
    flow = "<div class='evidence-trail-flow'>" + "<span class='trail-node'>" + "</span><span class='trail-arrow'>›</span><span class='trail-node'>".join(
        escape(label) for label in labels
    ) + "</span></div>"
    st.markdown(
        "<div class='evidence-trail-heading'><div><div class='eyebrow'>TRANSPARENT PROCESS TRACE</div>"
        "<div class='evidence-trail-title'>Evidence Trail</div></div>"
        "<div class='evidence-trail-note'>Processing steps and supporting evidence · no private reasoning</div></div>"
        + flow,
        unsafe_allow_html=True,
    )
    evidence_by_source = {
        item.get("source_id"): item
        for stage in stages
        if stage.get("id") == "evidence"
        for item in stage.get("items", [])
        if item.get("source_id")
    }
    for index, stage in enumerate(stages, start=1):
        status = stage.get("status", "not_found").replace("_", " ")
        with st.expander(
            f"{index:02d}  {stage.get('title', 'Stage')}  ·  {status.title()}",
            expanded=False,
        ):
            st.caption(stage.get("summary", ""))
            items = stage.get("items", [])
            if not items:
                st.info("This step produced no matching items.")
            for item_index, item in enumerate(items):
                title = item.get("title") or "Evidence item"
                st.markdown(f"**{escape(str(title))}**")
                detail = item.get("detail")
                if detail:
                    st.text(str(detail))
                excerpt = item.get("excerpt")
                if excerpt:
                    st.markdown("**Source passage**")
                    st.text(str(excerpt))
                related_ids = item.get("related_source_ids", [])
                if related_ids:
                    st.caption("Linked validated sources: " + ", ".join(related_ids))
                source_id = item.get("source_id")
                related = [source_id] if source_id else related_ids
                for related_id in related:
                    source = item if source_id else evidence_by_source.get(related_id, {})
                    document_id = source.get("document_id")
                    page = source.get("page_start") or source.get("page_number")
                    if document_id and page:
                        st.link_button(
                            f"Open {escape(str(source.get('filename') or related_id))} · page {page}",
                            f"http://127.0.0.1:8000/documents/{document_id}/file#page={page}",
                            key=f"trail-source-{index}-{item_index}-{related_id}",
                        )


def _render_mode_output(message, citations, services) -> None:
    payload = message.mode_payload
    mode = message.mode
    if not mode or not payload:
        return

    if mode == ResearchMode.DEEP_RESEARCH.value:
        with st.expander("Research process", expanded=False):
            st.markdown("**Questions investigated**")
            for question in payload.get("questions_investigated", []):
                st.markdown(f"- {question}")
            st.markdown(
                "**Documents searched:** "
                + (", ".join(payload.get("documents_searched", [])) or "None")
            )
            for step in payload.get("research_steps", []):
                st.caption(f"{step['title']} · {step['detail']}")
            missing = payload.get("missing_questions", [])
            if missing:
                st.markdown("**Unanswered questions**")
                for question in missing:
                    st.markdown(f"- {question}")

    if mode == ResearchMode.STUDY_MODE.value:
        _render_study_pack(message, payload.get("study_pack"), citations, services)

    if mode == ResearchMode.DATA_EXTRACTION.value:
        items = payload.get("extracted_items", [])
        if items:
            citation_map = {item["source_id"]: item for item in citations}
            rows = []
            for item in items:
                source = citation_map.get(item["source_id"], {})
                rows.append(
                    {
                        "Type": item["category"].title(),
                        "Extracted value": item["value"],
                        "Document": source.get("document_title")
                        or source.get("filename", ""),
                        "Page": source.get("page_start")
                        or source.get("page_number", ""),
                    }
                )
            st.dataframe(rows, hide_index=True, use_container_width=True)
            st.download_button(
                "Download extracted data as CSV",
                data=services.research_modes.extraction_csv(items, citations),
                file_name="evidence-ai-extracted-data.csv",
                mime="text/csv",
                key=f"export-extraction-{message.id}",
            )

    if mode == ResearchMode.EXECUTIVE_BRIEF.value:
        export_content = markdown_with_citations(message.content, citations)
        st.download_button(
            "Download brief as Markdown",
            data=export_content,
            file_name="evidence-ai-executive-brief.md",
            mime="text/markdown",
            key=f"export-brief-md-{message.id}",
        )
        if st.button("Prepare PDF export", key=f"prepare-brief-pdf-{message.id}"):
            try:
                st.session_state[f"brief-pdf-{message.id}"] = markdown_to_pdf(
                    export_content
                )
            except (EvidenceAIError, OSError, ValueError, RuntimeError) as exc:
                logger.exception("Could not export executive brief to PDF")
                st.error("Could not create the PDF export. Check application logs for details.")
        pdf_data = st.session_state.get(f"brief-pdf-{message.id}")
        if pdf_data:
            st.download_button(
                "Download brief as PDF",
                data=pdf_data,
                file_name="evidence-ai-executive-brief.pdf",
                mime="application/pdf",
                key=f"download-brief-pdf-{message.id}",
            )


def _render_study_pack(message, raw_pack, citations, services) -> None:
    if not raw_pack:
        return
    citation_ids = {
        item["source_id"]: item for item in citations
    }
    flashcards = raw_pack.get("flashcards", [])
    if flashcards:
        with st.expander(f"Flashcards · {len(flashcards)}"):
            for card in flashcards:
                st.markdown(f"**Q:** {card['question']}")
                refs = " ".join(
                    f"[{source_id}]"
                    for source_id in card.get("source_ids", [])
                    if source_id in citation_ids
                )
                st.markdown(f"**A:** {card['answer']} {refs}")

    questions = raw_pack.get("quiz_questions", [])
    if not questions:
        return
    st.markdown("#### Interactive quiz")
    attempts = services.database.get_quiz_attempts(message.id)
    summary = services.database.get_quiz_summary(message.id)
    if summary["attempt_count"]:
        st.caption(
            f"Quiz attempts · {summary['correct_count']} correct across "
            f"{summary['attempt_count']} submissions"
        )
    for question in questions:
        options = question.get("options", {})
        if not options:
            continue
        form_key = f"quiz-form-{message.id}-{question['id']}"
        with st.form(form_key):
            selected = st.radio(
                question["question"],
                options=list(options),
                format_func=lambda key, choices=options: f"{key}. {choices[key]}",
                key=f"quiz-choice-{message.id}-{question['id']}",
            )
            submitted = st.form_submit_button("Check answer")
        if submitted:
            try:
                services.research_modes.record_quiz_attempt(
                    message.id,
                    QuizAttemptRequest(
                        question_id=question["id"],
                        selected_option=selected,
                    ),
                )
                st.rerun()
            except (EvidenceAIError, OSError, sqlite3.Error, ValueError) as exc:
                logger.exception("Could not save quiz attempt")
                st.error("Could not save the quiz attempt. Check the selected answer and retry.")
        attempt = attempts.get(question["id"])
        if attempt:
            if attempt["is_correct"]:
                st.success("Correct.")
            else:
                st.info(
                    f"Not quite. The supported answer is "
                    f"{attempt['correct_option']}. "
                    f"{options.get(attempt['correct_option'], '')}"
                )
            refs = " ".join(
                f"[{source_id}]"
                for source_id in question.get("source_ids", [])
                if source_id in citation_ids
            )
            explanation = f"{question['explanation']} {refs}"
            st.markdown(_answer_with_links(explanation, citations))


def _render_intelligence_panel(
    services,
    selected_documents,
    citations,
    latest_assistant,
) -> None:
    st.markdown('<div class="eyebrow">INTELLIGENCE</div>', unsafe_allow_html=True)
    section_label("Sources in this answer", str(len(citations)))
    if citations:
        for citation in citations:
            page_start = citation["page_start"] or citation["page_number"]
            title = citation["document_title"] or citation["filename"]
            st.markdown(
                f"""
                <div class="evidence-card">
                  <div class="evidence-card-title">{escape(title)}</div>
                  <div class="evidence-card-meta">Page {page_start} · {citation['relevance_score']:.2f} relevance</div>
                  <div class="evidence-card-quote">{escape(citation['excerpt'])}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.link_button(
                f"Open page {page_start}",
                f"http://127.0.0.1:8000/documents/{citation['document_id']}/file#page={page_start}",
                key=f"source-link-{latest_assistant.id}-{citation['source_id']}",
                use_container_width=True,
            )
    else:
        st.caption("Validated sources appear here after an answer.")

    section_label("Document context", str(len(selected_documents)))
    if not selected_documents:
        st.caption("Select documents in the library to add them to context.")
    for document in selected_documents[:4]:
        metadata = document.extracted_metadata
        title = metadata.get("title") or document.filename
        st.markdown(
            f"""
            <div class="document-row">
              <div class="document-row-title">{escape(title)}</div>
              <div class="document-row-meta">{document.page_count} pages · {escape(document.document_type.replace('_', ' '))}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        status_pill(
            document.status.value.replace("_", " "),
            document.status.value,
        )
        details = [
            ("Author", metadata.get("author")),
            ("Organization", metadata.get("organization")),
            ("Date", metadata.get("date")),
        ]
        for label, value in details:
            if value:
                st.caption(f"{label} · {value}")

        topics = list(dict.fromkeys(
            metadata.get("main_topics", []) + metadata.get("keywords", [])
        ))
        if topics:
            section_label("Related topics")
            st.caption(" · ".join(str(topic) for topic in topics[:6]))
        entities = [
            value
            for value in (metadata.get("author"), metadata.get("organization"))
            if value
        ]
        if entities:
            section_label("Key entities")
            st.caption(" · ".join(entities[:8]))
        if metadata.get("major_sections"):
            section_label("Major sections")
            st.caption(" · ".join(str(item) for item in metadata["major_sections"][:5]))

    if latest_assistant and not citations:
        st.caption("No evidence cards were saved for this answer.")

    _render_consistency_dashboard(services, selected_documents)
    _render_knowledge_graph(services, selected_documents)


def _render_consistency_dashboard(services, selected_documents) -> None:
    section_label("Document consistency")
    ready_documents = [
        document
        for document in selected_documents
        if document.status == DocumentStatus.READY
    ]
    if not ready_documents:
        st.caption("Select processed documents to check for conflicts and information gaps.")
        return

    with st.expander("Analyze document consistency", expanded=False):
        labels = {document.id: document.filename for document in ready_documents}
        document_ids = st.multiselect(
            "Sources to analyze",
            options=list(labels),
            default=list(labels),
            format_func=lambda document_id: labels[document_id],
            key="consistency-document-filter",
        )
        question = st.text_input(
            "Ask about missing information (optional)",
            placeholder="e.g. Which acceptance criteria are missing?",
            key="consistency-missing-question",
        )
        if st.button(
            "Run consistency analysis",
            key="run-consistency-analysis",
            disabled=not document_ids,
            use_container_width=True,
        ):
            try:
                with st.spinner("Comparing statements and checking for documentation gaps..."):
                    result = services.consistency.analyze(
                        ConsistencyAnalysisRequest(
                            document_ids=document_ids,
                            question=question or None,
                        )
                    )
                st.session_state.consistency_result = result
                st.session_state.consistency_result_document_ids = document_ids
            except (
                EvidenceAIError,
                OSError,
                sqlite3.Error,
                ValueError,
                RuntimeError,
            ) as exc:
                logger.exception("Document consistency analysis failed")
                st.error("Could not analyze document consistency. Check application logs for details.")

        result = st.session_state.get("consistency_result")
        result_document_ids = st.session_state.get(
            "consistency_result_document_ids"
        )
        if not result or result_document_ids != document_ids:
            st.caption(
                "Analysis checks context-matched statements, version/date updates, "
                "and explicitly indicated gaps."
            )
            return

        st.caption(
            f"{len(result.contradictions)} potential conflicts · "
            f"{len(result.outdated_information)} possible updates · "
            f"{len(result.missing_information)} information gaps"
        )
        if not (
            result.contradictions
            or result.outdated_information
            or result.missing_information
        ):
            st.info(
                "No potential inconsistencies or explicit information gaps were "
                "identified in the selected document text."
            )
        for index, finding in enumerate(result.contradictions):
            with st.expander(
                f"{finding.severity.title()} · {finding.title}",
                expanded=index == 0,
            ):
                st.caption(
                    f"{finding.contradiction_type.replace('_', ' ').title()} · "
                    f"{finding.confidence:.0%} heuristic confidence"
                )
                st.markdown("**Statement A**")
                st.text(finding.statement_a.text)
                _render_consistency_citation(
                    finding.statement_a.citation,
                    f"consistency-{finding.id}-a",
                )
                st.markdown("**Statement B**")
                st.text(finding.statement_b.text)
                _render_consistency_citation(
                    finding.statement_b.citation,
                    f"consistency-{finding.id}-b",
                )
                st.caption(finding.explanation)
                st.info(f"Suggested verification: {finding.suggested_action}")

        for finding in result.outdated_information:
            with st.expander(
                "Possible update · "
                f"{finding.contradiction_type.replace('_', ' ').title()} · "
                f"{finding.statement_a.citation.filename} "
                f"p.{finding.statement_a.citation.page_number}",
                expanded=False,
            ):
                for label, statement, suffix in (
                    ("Older statement", finding.statement_a, "a"),
                    ("Newer statement", finding.statement_b, "b"),
                ):
                    st.markdown(f"**{label}**")
                    st.text(statement.text)
                    source_version = (
                        f" · version {statement.version}" if statement.version else ""
                    )
                    source_date = (
                        f" · source date {statement.source_date}"
                        if statement.source_date
                        else ""
                    )
                    st.caption(
                        f"{statement.citation.filename}{source_version}{source_date}"
                    )
                    _render_consistency_citation(
                        statement.citation,
                        f"consistency-{finding.id}-{suffix}",
                    )
                st.caption(finding.explanation)
                st.caption(
                    "Change appears intentional: "
                    f"{(finding.change_appears_intentional or 'not indicated').replace('_', ' ')}."
                )
                st.info(f"Suggested verification: {finding.suggested_action}")

        for gap in result.missing_information:
            with st.expander(f"Information gap · {gap.topic}", expanded=False):
                st.caption(
                    f"{gap.gap_type.replace('_', ' ').title()} · "
                    f"{gap.confidence:.0%} heuristic confidence"
                )
                st.write(gap.explanation)
                for index, citation in enumerate(gap.citations):
                    _render_consistency_citation(
                        citation,
                        f"consistency-{gap.id}-{index}",
                    )
        for note in result.analysis_notes:
            st.caption(note)


def _render_consistency_citation(citation, key: str) -> None:
    st.text(citation.excerpt)
    st.link_button(
        f"{citation.filename} · page {citation.page_number}",
        (
            f"http://127.0.0.1:8000/documents/{citation.document_id}/file"
            f"#page={citation.page_number}"
        ),
        key=key,
        use_container_width=True,
    )


def _render_knowledge_graph(services, selected_documents) -> None:
    section_label("Knowledge graph")
    ready_documents = [
        document
        for document in selected_documents
        if document.status == DocumentStatus.READY
    ]
    if not ready_documents:
        st.caption("Select processed documents to explore their entities and relationships.")
        return

    with st.expander("Explore document relationships", expanded=True):
        selected_ids = [document.id for document in ready_documents]
        document_ids = st.multiselect(
            "Graph sources",
            options=selected_ids,
            default=selected_ids,
            format_func=lambda document_id: next(
                item.filename for item in ready_documents if item.id == document_id
            ),
            key="knowledge-graph-documents",
        )
        filters = st.columns([1.3, 1])
        with filters[0]:
            query = st.text_input(
                "Search entities",
                placeholder="e.g. Python, regulation, Alice Smith",
                key="knowledge-graph-search",
            )
        with filters[1]:
            entity_types = [
                "All types",
                "person",
                "organization",
                "location",
                "concept",
                "technology",
                "date",
                "event",
                "project",
                "policy",
                "requirement",
                "product",
                "important_terminology",
                "document",
                "section",
            ]
            selected_type = st.selectbox(
                "Entity type",
                entity_types,
                key="knowledge-graph-type",
            )
        graph = services.knowledge_graph.get_graph(
            document_ids=document_ids,
            entity_type=None if selected_type == "All types" else selected_type,
            query=query or None,
            center_entity_id=st.session_state.get("knowledge-graph-center"),
            limit=80,
        )
        center_id = st.session_state.get("knowledge-graph-center")
        if center_id and st.button(
            "Show full filtered graph",
            key="reset-knowledge-graph-center",
        ):
            st.session_state.pop("knowledge-graph-center", None)
            st.rerun()
        if not graph.entities:
            st.info("No graph entities match these filters.")
            if center_id and st.button(
                "Clear expanded node",
                key="clear-knowledge-graph-center",
            ):
                st.session_state.pop("knowledge-graph-center", None)
                st.rerun()
            return

        selected_id = _render_interactive_graph(graph, center_id)
        if selected_id and selected_id != st.session_state.get("knowledge-graph-center"):
            st.session_state["knowledge-graph-center"] = selected_id
            st.rerun()
        entity_by_id = {entity.id: entity for entity in graph.entities}
        st.caption("Click an entity to expand its connections.")
        node_columns = st.columns(2)
        for index, entity in enumerate(graph.entities[:8]):
            with node_columns[index % 2]:
                if st.button(
                    entity.name,
                    key=f"knowledge-graph-node-{center_id or 'overview'}-{entity.id}",
                    help=(
                        f"{entity.entity_type.replace('_', ' ')} · "
                        f"{entity.confidence:.0%} extraction confidence"
                    ),
                    use_container_width=True,
                ):
                    st.session_state["knowledge-graph-center"] = entity.id
                    st.rerun()
        picker_key = f"knowledge-graph-node-picker-{center_id or 'overview'}"
        selected_to_expand = st.selectbox(
            "Select a node to explore its connections",
            options=[None, *entity_by_id],
            format_func=lambda entity_id: (
                "Choose an entity..."
                if entity_id is None
                else f"{entity_by_id[entity_id].name} · "
                f"{entity_by_id[entity_id].entity_type.replace('_', ' ')}"
            ),
            key=picker_key,
        )
        if st.button(
            "Expand selected node",
            disabled=selected_to_expand is None,
            key=f"expand-knowledge-graph-{center_id or 'overview'}",
            use_container_width=True,
        ):
            st.session_state["knowledge-graph-center"] = selected_to_expand
            st.rerun()
        selected_entity = next(
            (
                entity
                for entity in graph.entities
                if entity.id == (selected_id or st.session_state.get("knowledge-graph-center"))
            ),
            None,
        )
        if selected_entity:
            st.markdown(
                f"**{escape(selected_entity.name)}** · "
                f"{escape(selected_entity.entity_type.replace('_', ' '))} · "
                f"{selected_entity.confidence:.0%} extraction confidence"
            )
            for index, evidence in enumerate(selected_entity.evidence[:3]):
                st.caption(
                    f"{evidence.filename} · Page {evidence.page_number} · "
                    f"resolution match {evidence.resolution_confidence:.0%}"
                )
                st.markdown(f"> {escape(evidence.excerpt)}")
                st.link_button(
                    f"Open {evidence.filename} · page {evidence.page_number}",
                    f"http://127.0.0.1:8000/documents/{evidence.document_id}/file#page={evidence.page_number}",
                    key=f"graph-entity-evidence-{selected_entity.id}-{index}",
                )

        connected = [
            relationship
            for relationship in graph.relationships
            if selected_entity
            and selected_entity.id
            in (relationship.source_entity_id, relationship.target_entity_id)
        ]
        if connected:
            section_label("Relationships", str(len(connected)))
            for relationship in connected[:6]:
                st.markdown(
                    f"**{escape(relationship.source_name)}** "
                    f"`{escape(relationship.predicate)}` "
                    f"**{escape(relationship.target_name)}**"
                )
                for index, evidence in enumerate(relationship.evidence[:1]):
                    st.caption(
                        f"{evidence.filename} · Page {evidence.page_number} · "
                        f"{relationship.confidence:.0%} relation confidence"
                    )
                    st.markdown(f"> {escape(evidence.excerpt)}")
                    st.link_button(
                        f"Open relation source · page {evidence.page_number}",
                        f"http://127.0.0.1:8000/documents/{evidence.document_id}/file#page={evidence.page_number}",
                        key=f"graph-edge-evidence-{relationship.id}-{index}",
                    )


def _render_interactive_graph(graph, center_entity_id: str | None = None) -> str | None:
    import math

    import plotly.graph_objects as go

    count = len(graph.entities)
    positions = {
        entity.id: (
            math.cos(2 * math.pi * index / max(count, 1)),
            math.sin(2 * math.pi * index / max(count, 1)),
        )
        for index, entity in enumerate(graph.entities)
    }
    edge_x = []
    edge_y = []
    edge_hover = []
    for relation in graph.relationships:
        if (
            relation.source_entity_id not in positions
            or relation.target_entity_id not in positions
        ):
            continue
        source_x, source_y = positions[relation.source_entity_id]
        target_x, target_y = positions[relation.target_entity_id]
        edge_x.extend([source_x, target_x, None])
        edge_y.extend([source_y, target_y, None])
        edge_hover.extend(
            [
                f"{relation.source_name} {relation.predicate} {relation.target_name}",
                f"{relation.source_name} {relation.predicate} {relation.target_name}",
                "",
            ]
        )
    figure = go.Figure()
    if edge_x:
        figure.add_trace(
            go.Scatter(
                x=edge_x,
                y=edge_y,
                mode="lines",
                line={"color": "#4c5868", "width": 1.2},
                hoverinfo="text",
                hovertext=edge_hover,
                showlegend=False,
            )
        )
    palette = {
        "person": "#d9a441",
        "organization": "#7aa2f7",
        "location": "#83c092",
        "concept": "#b69df8",
        "technology": "#59c3c3",
        "date": "#e38b8b",
        "event": "#f0a36d",
        "project": "#83aaff",
        "policy": "#ce8ac8",
        "requirement": "#df8a69",
        "product": "#93b7a5",
        "important_terminology": "#c5a5ed",
        "document": "#8fa0b4",
        "section": "#9fa86e",
    }
    figure.add_trace(
        go.Scatter(
            x=[positions[entity.id][0] for entity in graph.entities],
            y=[positions[entity.id][1] for entity in graph.entities],
            mode="markers+text",
            text=[
                entity.name if len(entity.name) <= 24 else entity.name[:21] + "..."
                for entity in graph.entities
            ],
            textposition="top center",
            customdata=[entity.id for entity in graph.entities],
            hovertext=[
                f"{entity.name}<br>{entity.entity_type.replace('_', ' ')}"
                f"<br>{len(entity.evidence)} source mentions"
                for entity in graph.entities
            ],
            hoverinfo="text",
            marker={
                "size": 15,
                "color": [
                    palette.get(entity.entity_type, "#aab5c4")
                    for entity in graph.entities
                ],
                "line": {"color": "#e7edf5", "width": 0.8},
            },
            showlegend=False,
        )
    )
    figure.update_layout(
        height=330,
        margin={"l": 8, "r": 8, "t": 12, "b": 8},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        clickmode="event+select",
        dragmode="select",
        xaxis={"visible": False, "fixedrange": True},
        yaxis={"visible": False, "fixedrange": True},
        showlegend=False,
    )
    chart_state = st.plotly_chart(
        figure,
        use_container_width=True,
        on_select="rerun",
        selection_mode="points",
        key=f"knowledge-graph-chart-{center_entity_id or 'overview'}",
        config={"displayModeBar": False},
    )
    points = chart_state.selection.points
    if points:
        selected = points[0].get("customdata")
        if isinstance(selected, list):
            selected = selected[0] if selected else None
        return selected if isinstance(selected, str) else None
    return None


def _render_document_row(document) -> None:
    metadata = document.extracted_metadata
    title = metadata.get("title") or document.filename
    status_text = document.status.value.replace("_", " ")
    st.markdown(
        f"""
        <div class="document-row">
          <div class="document-row-title">{escape(title)}</div>
          <div class="document-row-meta">{escape(document.filename)} · {document.page_count} pages · {document.chunk_count} passages · {escape(status_text)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_answer_actions(message, services) -> None:
    action_columns = st.columns([1.0, 1.1, 1.05, 1.05, 2.8])
    with action_columns[0]:
        copy_button(message.content, message.id)
    with action_columns[1]:
        if st.button(
            "Regenerate",
            key=f"regenerate-{message.id}",
            disabled=message.mode is not None,
            help=(
                "Regeneration is available for Ask Anything responses."
                if message.mode
                else None
            ),
        ):
            st.session_state.regenerate_message_id = message.id
            st.rerun()
    with action_columns[2]:
        if st.button("Helpful", key=f"helpful-{message.id}"):
            st.session_state.feedback_by_message[message.id] = "helpful"
    with action_columns[3]:
        if st.button("Not helpful", key=f"not-helpful-{message.id}"):
            st.session_state.feedback_by_message[message.id] = "not helpful"
    with action_columns[4]:
        already_saved = services.conversations.is_answer_saved(message.id)
        if st.button(
            "Saved" if already_saved else "Save answer",
            key=f"save-answer-{message.id}",
            disabled=already_saved,
        ):
            services.conversations.save_answer(message.id)
            st.rerun()
    feedback = st.session_state.feedback_by_message.get(message.id)
    if feedback:
        st.caption(f"Feedback recorded · {feedback}")


def _render_suggestions(compact: bool = False) -> None:
    label = "Try a follow-up" if compact else "A few useful starting points"
    section_label(label)
    suggestions = SUGGESTED_QUESTIONS if not compact else (
        "Show me the strongest supporting passage",
        "What is missing from these sources?",
    )
    suggestion_columns = st.columns(len(suggestions))
    for index, (column, suggestion) in enumerate(zip(suggestion_columns, suggestions)):
        with column:
            if st.button(
                suggestion,
                key=f"suggestion-{compact}-{index}",
                use_container_width=True,
            ):
                st.session_state.pending_question = suggestion
                st.rerun()


def _submit_question(
    services,
    question: str,
    selected_documents,
    mode: ResearchMode,
) -> None:
    try:
        with st.spinner("Searching sources and checking each claim against evidence..."):
            document_ids = [document.id for document in selected_documents]
            if mode == ResearchMode.ASK_ANYTHING:
                response = services.chat.answer(
                    ChatRequest(
                        question=question,
                        conversation_id=st.session_state.conversation_id,
                        document_ids=document_ids,
                    )
                )
            else:
                response = services.research_modes.run(
                    ResearchModeRequest(
                        mode=mode,
                        question=question,
                        conversation_id=st.session_state.conversation_id,
                        document_ids=document_ids,
                    )
                )
        _store_grounding(services, response)
        st.rerun()
    except (EvidenceAIError, OSError, sqlite3.Error, ValueError, RuntimeError) as exc:
        logger.exception("Question answering failed")
        st.error("Could not answer the question. Check the selected documents and retry.")


def _regenerate_answer(services, message_id: str) -> None:
    try:
        messages = services.database.get_messages(st.session_state.conversation_id)
        target_index = next(
            (index for index, message in enumerate(messages) if message.id == message_id),
            None,
        )
        if target_index is None or messages[target_index].role != "assistant":
            raise ValueError("The answer to regenerate could not be found.")
        question = _question_for_answer(messages, message_id)
        if not question:
            raise ValueError("There is no user question to regenerate.")
        with st.spinner("Retrieving fresh evidence and regenerating the answer..."):
            response = services.chat.answer(
                ChatRequest(
                    question=question,
                    conversation_id=st.session_state.conversation_id,
                    document_ids=st.session_state.selected_document_ids,
                ),
                record_user_message=False,
            )
        _store_grounding(services, response)
    except (EvidenceAIError, OSError, sqlite3.Error, ValueError, RuntimeError) as exc:
        logger.exception("Could not regenerate answer %s", message_id)
        st.error("Could not regenerate the answer. Check application logs for details.")


def _store_grounding(services, response) -> None:
    assistant_message = next(
        (
            message
            for message in reversed(
                services.database.get_messages(response.conversation_id)
            )
            if message.role == "assistant"
        ),
        None,
    )
    if assistant_message:
        st.session_state.grounding_by_message[assistant_message.id] = (
            response.confidence_label,
            response.evidence_coverage,
        )


def _ensure_workspace(services) -> None:
    if not st.session_state.conversation_id:
        st.session_state.conversation_id = services.chat.create_conversation()


def _render_comparison(services, ready_documents) -> None:
    if len(ready_documents) < 2:
        st.info("Add at least two processed documents to compare them.")
        return
    first, second = st.columns(2)
    labels = {document.id: document.filename for document in ready_documents}
    with first:
        first_id = st.selectbox(
            "First document",
            options=list(labels),
            format_func=lambda document_id: labels[document_id],
            key="compare-first",
        )
    with second:
        second_id = st.selectbox(
            "Second document",
            options=list(labels),
            index=1,
            format_func=lambda document_id: labels[document_id],
            key="compare-second",
        )
    if first_id == second_id:
        st.warning("Choose two different documents.")
    elif st.button("Compare documents", key="run-comparison"):
        try:
            response = services.research_modes.run(
                ResearchModeRequest(
                    mode=ResearchMode.COMPARE_DOCUMENTS,
                    question=(
                        "Compare the selected documents across their arguments, "
                        "definitions, dates, requirements, methods, conclusions, "
                        "recommendations, data, contradictions, and missing information."
                    ),
                    document_ids=[first_id, second_id],
                )
            )
            st.session_state.conversation_id = response.conversation_id
            st.session_state.active_view = "workspace"
            st.rerun()
        except (EvidenceAIError, OSError, sqlite3.Error, ValueError, RuntimeError) as exc:
            logger.exception("Document comparison failed")
            st.error("Could not compare the documents. Check application logs for details.")


def _recent_insights(services, conversations):
    insights = []
    for conversation in conversations:
        messages = services.database.get_messages(conversation.id)
        assistant = next(
            (message for message in reversed(messages) if message.role == "assistant"),
            None,
        )
        if not assistant:
            continue
        question = _question_for_answer(messages, assistant.id)
        if question:
            citations = services.database.get_message_citations(assistant.id)
            source_count = len(citations)
            insights.append(
                {
                    "question": question,
                    "answer": _truncate(assistant.content, 220),
                    "sources": f"{source_count} validated source"
                    + ("" if source_count == 1 else "s"),
                }
            )
    return insights


def _question_for_answer(messages, answer_id: str) -> str | None:
    answer_index = next(
        (index for index, message in enumerate(messages) if message.id == answer_id),
        None,
    )
    if answer_index is None:
        return None
    return next(
        (
            message.content
            for message in reversed(messages[:answer_index])
            if message.role == "user"
        ),
        None,
    )


def _answer_with_links(answer: str, citations: list[dict]) -> str:
    rendered = answer
    for citation in citations:
        page_start = citation["page_start"] or citation["page_number"]
        page_end = citation["page_end"] or page_start
        page_label = (
            f"Page {page_start}"
            if page_start == page_end
            else f"Pages {page_start}-{page_end}"
        )
        title = citation["document_title"] or citation["filename"]
        link_label = _escape_markdown_label(f"{title}, {page_label}")
        link = (
            f"http://127.0.0.1:8000/documents/{citation['document_id']}/file"
            f"#page={page_start}"
        )
        rendered = rendered.replace(
            f"[{citation['source_id']}]",
            f"[{link_label}]({link})",
        )
    return rendered


def _context_strip(selected_documents) -> str:
    if not selected_documents:
        return (
            '<div class="context-strip">No document context selected · '
            "Choose sources from the library</div>"
        )
    chips = "".join(
        f'<span class="context-chip">{escape(document.filename)}</span>'
        for document in selected_documents[:3]
    )
    extra = (
        f'<span>+{len(selected_documents) - 3} more</span>'
        if len(selected_documents) > 3
        else ""
    )
    return (
        '<div class="context-strip"><span>Using</span>'
        f"{chips}{extra}<span>· Evidence is retrieved again for each question</span></div>"
    )


def _export_conversation(messages, services) -> str:
    lines = ["# EVIDENCE AI conversation", ""]
    for message in messages:
        heading = "You" if message.role == "user" else "EVIDENCE AI"
        lines.extend([f"## {heading}", "", message.content, ""])
        if message.role == "assistant":
            citations = services.database.get_message_citations(message.id)
            if citations:
                lines.append("Sources:")
                for citation in citations:
                    page = citation["page_start"] or citation["page_number"]
                    lines.append(
                        f"- {citation['document_title'] or citation['filename']}, "
                        f"page {page}: {citation['excerpt']}"
                    )
                lines.append("")
    return "\n".join(lines)


def _empty_state(title: str, description: str) -> None:
    st.markdown(
        f"""
        <div class="empty-state">
          <div class="empty-state-title">{escape(title)}</div>
          <div class="empty-state-copy">{escape(description)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _truncate(value: str, limit: int) -> str:
    return value if len(value) <= limit else value[: limit - 1].rstrip() + "…"


def _format_datetime(value) -> str:
    return value.strftime("%b %d, %H:%M")


def _escape_markdown_label(value: str) -> str:
    return (
        value.replace("\\", "\\\\")
        .replace("[", "\\[")
        .replace("]", "\\]")
        .replace("(", "\\(")
        .replace(")", "\\)")
    )


if __name__ == "__main__":
    main()
