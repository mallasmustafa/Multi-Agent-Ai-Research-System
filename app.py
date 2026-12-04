import time
import re
import streamlit as st
from agents import build_search_agent, build_reader_agent, writer_chain, critic_chain

st.set_page_config(
    page_title="Multi-Agent AI Research System",
    page_icon="🔬",
    layout="wide",
)


def _to_text(content) -> str:
    if isinstance(content, (set, list)):
        return "\n".join(str(item) for item in content)
    return str(content)


def _extract_score(critique_text: str) -> str:
    match = re.search(r"Score:\s*(\d+(?:\.\d+)?\s*/\s*10)", critique_text, re.IGNORECASE)
    return match.group(1) if match else "N/A"


# Sidebar
with st.sidebar:
    st.header("⚙️ Pipeline Settings")
    cooldown = st.slider(
        "Cooldown between steps (seconds)",
        min_value=0,
        max_value=20,
        value=8,
        help="Helps stay under Groq's Tokens-Per-Minute (TPM) rate limit.",
    )
    st.divider()
    st.markdown("**Agent Workflow**")
    st.markdown(
        "1. 🔍 **Search Agent** — Finds sources via Tavily\n"
        "2. 🌐 **Reader Agent** — Scrapes top URL\n"
        "3. ✍️ **Writer Agent** — Drafts structured report\n"
        "4. 🧐 **Critic Agent** — Scores & reviews report"
    )
    if st.button("🗑️ Clear History", use_container_width=True):
        st.session_state.pop("last_result", None)
        st.session_state.pop("last_topic", None)
        st.rerun()

# Main Header
st.title("🔬 Multi-Agent AI Research System")
st.caption("Automated web research, deep scraping, report writing, and quality critique powered by LangChain & Groq.")

# Input Form
with st.form("research_form"):
    topic = st.text_input(
        "Enter your research topic:",
        placeholder="e.g., Impact of Solid-State Batteries on Electric Vehicles in 2026",
    )
    submitted = st.form_submit_button("🚀 Start Research", type="primary", use_container_width=True)

if submitted:
    if not topic.strip():
        st.warning("Please enter a research topic first.")
    else:
        state = {}
        try:
            with st.status("Running Multi-Agent Research Pipeline...", expanded=True) as status:
                # Step 1: Search Agent
                st.write("🔍 **Step 1/4:** Search Agent is gathering recent sources...")
                search_agent = build_search_agent()
                search_result = search_agent.invoke({
                    "messages": [("user", f"Find recent and reliable information on the topic: {topic}")]
                })
                state["search_result"] = _to_text(search_result["messages"][-1].content)
                st.write("✅ Search complete.")

                if cooldown > 0:
                    time.sleep(cooldown)

                # Step 2: Reader Agent
                st.write("🌐 **Step 2/4:** Reader Agent is scraping top URL for deeper context...")
                reader_agent = build_reader_agent()
                reader_result = reader_agent.invoke({
                    "messages": [(
                        "user",
                        f"based on the following search results about '{topic}': "
                        f"pick the most relevant URL and scrape it for deeper content.\n\n"
                        f"Search Results:\n{state['search_result'][:800]}"
                    )]
                })
                state["scrapped_content"] = _to_text(reader_result["messages"][-1].content)
                st.write("✅ Scraping complete.")

                if cooldown > 0:
                    time.sleep(cooldown)

                # Step 3: Writer Agent
                st.write("✍️ **Step 3/4:** Writer Agent is synthesizing the research report...")
                combined_research = (
                    f"SEARCH RESULTS:\n{state['search_result']}\n\n"
                    f"SCRAPPED CONTENT:\n{state['scrapped_content']}"
                )
                state["report"] = writer_chain.invoke({
                    "topic": topic,
                    "research": combined_research,
                })
                st.write("✅ Report drafted.")

                if cooldown > 0:
                    time.sleep(cooldown)

                # Step 4: Critic Agent
                st.write("🧐 **Step 4/4:** Critic Agent is evaluating the report...")
                state["critique"] = critic_chain.invoke({
                    "report": state["report"],
                })
                st.write("✅ Evaluation complete.")

                status.update(label="Research pipeline finished!", state="complete", expanded=False)

            st.session_state["last_result"] = state
            st.session_state["last_topic"] = topic

        except Exception as e:
            st.error(f"Pipeline failed: {e}")

# Display Results
if "last_result" in st.session_state:
    res = st.session_state["last_result"]
    saved_topic = st.session_state.get("last_topic", "Research Report")

    st.divider()
    col1, col2 = st.columns([3, 1])
    with col1:
        st.subheader(f"📄 Results for: {saved_topic}")
    with col2:
        st.metric("Critic Score", _extract_score(res.get("critique", "")))

    tab_report, tab_critique, tab_search, tab_scraped = st.tabs([
        "📑 Final Report",
        "🧐 Critic Evaluation",
        "🔍 Search Results",
        "🌐 Scraped Content",
    ])

    with tab_report:
        st.markdown(res.get("report", ""))
        st.download_button(
            label="⬇️ Download Report (.md)",
            data=res.get("report", ""),
            file_name=f"{saved_topic.lower().replace(' ', '_')[:40]}_report.md",
            mime="text/markdown",
        )

    with tab_critique:
        st.markdown(res.get("critique", ""))

    with tab_search:
        st.text_area("Raw Search Output", res.get("search_result", ""), height=350)

    with tab_scraped:
        st.text_area("Scraped Page Content", res.get("scrapped_content", ""), height=350)