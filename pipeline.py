import time
from agents import build_search_agent , build_reader_agent , writer_chain , critic_chain

def run_research_pipeline(topic:str)-> dict:
    #Step 1 : Search Agent
    state = {}
    print("\n"+"="*50)
    print("Step 1: Search Agent is working ...")
    print("="*50)
    search_agent = build_search_agent()
    search_result =  search_agent.invoke({
        "messages":[("user",f"Find recent and reliable information on the topic: {topic}")]
    })
    raw_content = search_result["messages"][-1].content
    if isinstance(raw_content, (set, list)):
        state["search_result"] = "\n".join(str(item) for item in raw_content)
    else:
        state["search_result"] = str(raw_content)
    print("\nsearch result:", state["search_result"])
    time.sleep(8)

    #Step 2 : Reader Agent
    print("\n"+"="*50)
    print("Step 2: Reader Agent is scraping top resources ...")
    print("="*50)
    reader_agent = build_reader_agent()
    reader_result = reader_agent.invoke({
        "messages":[("user",
                     f"based on the following search results about '{topic}':"
                     f"pick the most relevent URL and scrape it for depper content. \n \n"
                     f"Search Results: \n" + state["search_result"][:800]
        )]
    })
    state["scrapped_content"] = reader_result["messages"][-1].content
    print("\n scrapped content :",state["scrapped_content"])
    time.sleep(8)

    #Step 3 : Writer Agent
    print("\n"+"="*50)
    print("Step 3: Writer Agent is generating the final report ...")
    print("="*50)
    combined_research = (
        f"SEARCH RESULTS:\n {state['search_result']} \n \n"
        f"SCRAPPED CONTENT:\n {state['scrapped_content']}"
    )
    state["report"] = writer_chain.invoke({
        "topic": topic,
        "research" : combined_research
    })
    print("\n final report :",state["report"])
    time.sleep(8)

    #Step 4 : Critic Agent
    print("\n"+"="*50)
    print("Step 4: Critic Agent is evaluating the report ...")
    print("="*50)
    state["critique"] = critic_chain.invoke({
        "report" : state["report"]
    })
    print("\n critique :",state["critique"])

    return state

if __name__ == "__main__":
    topic = input("Enter the research topic: ")
    run_research_pipeline(topic)