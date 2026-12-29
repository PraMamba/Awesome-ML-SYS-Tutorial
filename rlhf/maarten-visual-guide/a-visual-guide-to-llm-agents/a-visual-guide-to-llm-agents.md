# A Visual Guide to LLM Agents

### Exploring the main components of Single- and Multi-Agents

LLM Agents are becoming widespread, seemingly taking over the “regular” conversational LLM we are familiar with. These incredible capabilities are not easily created and require many components working in tandem.

![](./pics/c3177e12-432e-4e41-814f-6febf7a35f68_1360x972.png)

With over 60 custom visuals in this post, you will explore the field of LLM Agents, their main components, and explore Multi-Agent frameworks.

👈 click on the stack of lines on the left to see a Table of Contents(ToC)

# What Are LLM Agents?

To understand what LLM Agents are, let us first explore the basic capabilities of an LLM. Traditionally, an LLM does nothing more than next-token prediction.

![](./pics/495cca88-574b-4ace-b785-d6d6746e8f81_1500x504.png)

By sampling many tokens in a row, we can mimic conversations and use the LLM to give more extensive answers to our queries.

![](./pics/6cc95dc7-b956-425c-a548-3f1f9f3f4fd1_1500x260.png)

However, when we continue the “conversation”, any given LLM will showcase one of its main disadvantages. It does not remember conversations!

![](./pics/969ff525-cab0-419e-9d83-3d85c1acfbe9_1716x544.png)

There are many other tasks that LLMs often fail at, including basic math like multiplication and division:

![](./pics/ff414a39-4acb-4762-b902-433e5c8aadf1_1592x464.png)

Does this mean LLMs are horrible? Definitely not! There is no need for LLMs to be capable of everything as we can compensate for their disadvantage through external tools, memory, and retrieval systems.

Through external systems, the capabilities of the LLM can be enhanced. Anthropic calls this “The Augmented LLM”.

![](./pics/4d245ca0-e18a-4b40-91d6-9d7247f2b83f_1332x584.png)

For instance, when faced with a math question, the LLM may decide to use the appropriate tool (a calculator).

![](./pics/56ec0862-cffb-45cc-a8d3-aa0581719d2d_1592x464.png)

So is this “Augmented LLM” then an Agent? No, and maybe a bit yes…

Let’s start with a definition of Agents: 1

An agent is anything that can be viewed as perceiving its environment through sensors and acting upon that environment through actuators.

— Russell & Norvig, AI: A Modern Approach (2016)

Agents interact with their environment and typically consist of several important components:

- Environments — The world the agent interacts with
- Sensors — Used to observe the environment
- Actuators — Tools used to interact with the environment
- Effectors — The “brain” or rules deciding how to go from observations to actions

![](./pics/5f575b4a-783e-4ca5-be3f-c9ef7086b0da_1180x608.png)

This framework is used for all kinds of agents that interact with all kinds of environments, like robots interacting with their physical environment or AI agents interacting with software.

We can generalize this framework a bit to make it suitable for the “Augmented LLM” instead.

![](./pics/e5cdee7c-ac55-4185-95fb-d88cc6395bf0_1180x608.png)

Using the “Augmented” LLM, the Agent can observe the environment through textual input (as LLMs are generally textual models) and perform certain actions through its use of tools (like searching the web).

To select which actions to take, the LLM Agent has a vital component: its ability to plan. For this, LLMs need to be able to “reason” and “think” through methods like chain-of-thought.

![](./pics/7cc4d8b1-bb2b-45f1-a17e-a53357d3d999_1228x1004.png)

For more information about reasoning, check out The Visual Guide to Reasoning LLMs

Using this reasoning behavior, LLM Agents will plan out the necessary actions to take.

![](./pics/8bebdfdf-74f8-4a3b-a54f-b7d643e97f63_1156x588.png)

This planning behavior allows the Agent to understand the situation (LLM), plan next steps (planning), take actions (tools), and keep track of the taken actions (memory).

![](./pics/cece7ade-43c2-497a-8e78-e61cfcf467ac_1032x720.png)

Depending on the system, you can LLM Agents with varying degrees of autonomy.

![](./pics/98d5ce2c-e9ba-4f67-bc11-e62983f890a1_1736x1140.png)

Depending on who you ask, a system is more “agentic” the more the LLM decides how the system can behave.

In the next sections, we will go through various methods of autonomous behavior through the LLM Agent’s three main components: Memory, Tools, and Planning.

# Memory

LLMs are forgetful systems, or more accurately, do not perform any memorization at all when interacting with them.

For instance, when you ask an LLM a question and then follow it up with another question, it will not remember the former.

![](./pics/7c6d3e7a-5cc0-440e-a3d6-3ddee9cd73f0_1032x568.png)

We typically refer to this as short-term memory, also called working memory, which functions as a buffer for the (near-) immediate context. This includes recent actions the LLM Agent has taken.

However, the LLM Agent also needs to keep track of potentially dozens of steps, not only the most recent actions.

![](./pics/d93050da-f962-426c-87bc-9742b896e008_1320x888.png)

This is referred to as long-term memory as the LLM Agent could theoretically take dozens or even hundreds of steps that need to be memorized.

![](./pics/81dfc42c-2cbd-4a1d-9430-4ac2518d4490_936x696.png)

Let’s explore several tricks for giving these models memory.

## Short-Term Memory

The most straightforward method for enabling short-term memory is to use the model's context window, which is essentially the number of tokens an LLM can process.

![](./pics/3512b33d-3987-41b9-8ab5-4db78718d6e1_1032x460.png)

The context window tends to be at least 8192 tokens and sometimes can scale up to hundreds of thousands of tokens!

A large context window can be used to track the full conversation history as part of the input prompt.

![](./pics/66e6afca-afc6-4a3f-a4b0-4d11e050c558_1204x616.png)

This works as long as the conversation history fits within the LLM’s context window and is a nice way of mimicking memory. However, instead of actually memorizing a conversation, we essentially “tell” the LLM what that conversation was.

For models with a smaller context window, or when the conversation history is large, we can instead use another LLM to summarize the conversations that happened thus far.

![](./pics/11f97b1d-737b-4843-b8a3-4ad1ac24b173_1320x812.png)

By continuously summarizing conversations, we can keep the size of this conversation small. It will reduce the number of tokens while keeping track of only the most vital information.

## Long-term Memory

Long-term memory in LLM Agents includes the agent’s past action space that needs to be retained over an extended period.

A common technique to enable long-term memory is to store all previous interactions, actions, and conversations in an external vector database.

To build such a database, conversations are first embedded into numerical representations that capture their meaning.

![](./pics/8420e846-ec02-4101-a0c1-ad9ba1d4a4d7_1028x660.png)

After building the database, we can embed any given prompt and find the most relevant information in the vector database by comparing the prompt embedding with the database embeddings.

![](./pics/47304195-33bd-4637-b18e-ad7c57c8aa2c_1028x756.png)

This method is often referred to as Retrieval-Augmented Generation(RAG).

Long-term memory can also involve retaining information from different sessions. For instance, you might want an LLM Agent to remember any research it has done in previous sessions.

Different types of information can also be related to different types of memory to be stored. In psychology, there are numerous types of memory to differentiate, but the Cognitive Architectures for Language Agents paper coupled four of them to LLM Agents. 2

![](./pics/a56c3d15-e512-4bf3-9815-d42cc01ccfa1_1204x416.png)

This differentiation helps in building agentic frameworks. Semantic memory(facts about the world) might be stored in a different database than working memory(current and recent circumstances).

# Tools

Tools allow a given LLM to either interact with an external environment (such as databases) or use external applications (such as custom code to run).

![](./pics/9dfac69b-7b8a-4eee-ad04-8a06ea3be617_1272x176.png)

Tools generally have two use cases: fetching data to retrieve up-to-date information and taking action like setting a meeting or ordering food.

To actually use a tool, the LLM has to generate text that fits with the API of the given tool. We tend to expect strings that can be formatted to JSON so that it can easily be fed to a code interpreter.

![](./pics/87b42a6f-87a8-4057-8975-969293f73bb2_1460x420.png)

Note that this is not limited to JSON, we can also call the tool in code itself!

You can also generate custom functions that the LLM can use, like a basic multiplication function. This is often referred to as function calling.

![](./pics/8152f4a2-34d4-40ee-8445-25b4eed4b179_1460x364.png)

Some LLMs can use any tools if they are prompted correctly and extensively. Tool-use is something that most current LLMs are capable of.

![](./pics/20f31f7e-cce9-4c5f-bf94-f46eb635f700_1460x304.png)

A more stable method for accessing tools is by fine-tuning the LLM (more on that later!).

Tools can either be used in a given order if the agentic framework is fixed…

![](./pics/36192526-b953-4f5a-a2fa-9bde40a827ef_1624x648.png)

…or the LLM can autonomously choose which tool to use and when. LLM Agents, like the above image, are essentially sequences of LLM calls (but with autonomous selection of actions/tools/etc.).

![](./pics/36870bf2-e0e5-42d7-bcdc-45b1a1ab7c15_1520x556.png)

In other words, the output of intermediate steps is fed back into the LLM to continue processing.

![](./pics/b5d354e0-d89b-417f-9df7-ffe40985852d_1460x568.png)

## Toolformer

Tool use is a powerful technique for strengthening LLMs' capabilities and compensating for their disadvantages. As such, research efforts on tool use and learning have seen a rapid surge in the last few years.

![](./pics/0f533a89-9af8-482c-aac6-f1806801b725_1284x820.png)

Annotated and cropped picture of the “Tool Learning with Large Language Models: A Survey” paper. With an increasing focus on tool use, (Agentic) LLMs are expected to become more powerful.

Much of this research involves not only prompting LLMs for tool use but training them specifically for tool use instead.

One of the first techniques to do so is called Toolformer, a model trained to decide which APIs to call and how. 3

It does so by using the `[` and `]` tokens to indicate the start and end of calling a tool. When given a prompt, for example “What is 5 times 3?”, it starts generating tokens until it reaches the `[` token.

![](./pics/4f2fe527-6e4c-45b6-bfcf-ff34c4672c01_1592x208.png)

After that, it generates tokens until it reaches the `→` token which indicates that the LLM stops generating tokens.

![](./pics/43bbc573-bebc-4057-82f8-6718be598770_1592x312.png)

Then, the tool will be called, and the output will be added to the tokens generated thus far.

![](./pics/4d88be14-0d49-433c-a2c6-ab0e96b041c0_1592x348.png)

The `]` symbol indicates that the LLM can now continue generating if necessary.

Toolformer creates this behavior by carefully generating a dataset with many tool uses the model can train on. For each tool, a few-shot prompt is manually created and used to sample outputs that use these tools.

![](./pics/20cdf6b6-47d7-4ffd-bc51-b1cb38500bbe_1460x1068.png)

The outputs are filtered based on correctness of the tool use, output, and loss decrease. The resulting dataset is used to train an LLM to adhere to this format of tool use.

Since the release of Toolformer, there have been many exciting techniques such as LLMs that can use thousands of tools (ToolLLM 4) or LLMs that can easily retrieve the most relevant tools (Gorilla 5).

Either way, most current LLMs (beginning of 2025) have been trained to call tools easily through JSON generation (as we saw before).

## Model Context Protocol (MCP)

Tools are an important component of Agentic frameworks, allowing LLMs to interact with the world and extend their capabilities. However, enabling tool use when you have many different API becomes troublesome as any tool needs to be:

- Manually tracked and fed to the LLM
- Manually described (including its expected JSON schema)
- Manually updated whenever its API changes

![](./pics/4392e0ed-f13e-4f6c-9b26-7804498a94ae_1624x828.png)

To make tools easier to implement for any given Agentic framework, Anthropic developed the Model Context Protocol (MCP). 6 MCP standardizes API access for services like weather apps and GitHub.

It consists of three components:

- MCP Host — LLM application (such as Cursor) that manages connections
- MCP Client — Maintains 1:1 connections with MCP servers
- MCP Server — Provides context, tools, and capabilities to the LLMs

![](./pics/24c1c103-b26f-4fb2-8089-6a5b0696a99f_1624x764.png)

For example, let’s assume you want a given LLM application to summarize the 5 latest commits from your repository.

The MCP Host (together with the client) would first call the MCP Server to ask which tools are available.

![](./pics/2ecb19e6-53fd-414e-a729-dab86c43b189_1624x780.png)

The LLM receives the information and may choose to use a tool. It sends a request to the MCP Server via the Host, then receives the results, including the tool used.

![](./pics/7bf83696-db99-437a-bd3e-7c638f6445b6_1624x616.png)

Finally, the LLM receives the results and can parse an answer to the user.

![](./pics/29c46b51-7d88-403e-8e47-2eb82e1bb6a7_1624x616.png)

This framework makes creating tools easier by connecting to MCP Servers that any LLM application can use. So when you create an MCP Server to interact with Github, any LLM application that supports MCP can use it.

# Planning

Tool use allows an LLM to increase its capabilities. They are typically called using JSON-like requests.

But how does the LLM, in an agentic system, decide which tool to use and when?

This is where planning comes in. Planning in LLM Agents involves breaking a given task up into actionable steps.

![](./pics/39a6b7eb-0700-4cde-bbe3-59b6d99baee8_1460x540.png)

This plan allows the model to iteratively reflect on past behavior and update the current plan if necessary.

![](./pics/e521c2fc-6aee-435f-833f-8247b12d1e5d_1460x224.png)

I love it when a plan comes together!

To enable planning in LLM Agents, let’s first look at the foundation of this technique, namely reasoning.

## Reasoning

Planning actionable steps requires complex reasoning behavior. As such, the LLM must be able to showcase this behavior before taking the next step in planning out the task.

“Reasoning” LLMs are those that tend to “think” before answering a question.

![](./pics/8cdd114b-427f-454f-9e85-ee5d241d266f_1668x1060.png)

I am using the terms “reasoning” and “thinking” a bit loosely as we can argue whether this is human-like thinking or merely breaking the answer down to structured steps.

This reasoning behavior can be enabled by roughly two choices: fine-tuning the LLM or specific prompt engineering.

With prompt engineering, we can create examples of the reasoning process that the LLM should follow. Providing examples (also called few-shot prompting 7) is a great method for steering the LLM’s behavior.

![](./pics/a05700ec-3ef5-4071-80b3-f97093196928_1480x748.png)

This methodology of providing examples of thought processes is called Chain-of-Thought and enables more complex reasoning behavior. 8

Chain-of-thought can also be enabled without any examples (zero-shot prompting) by simply stating “Let’s think step-by-step”. 9

![](./pics/028e3be4-f1f5-451a-b441-20fcae781aac_1648x280.png)

When training an LLM, we can either give it a sufficient amount of datasets that include thought-like examples or the LLM can discover its own thinking process.

A great example is DeepSeek-R1 where rewards are used to guide the usage of thinking processes.

![](./pics/5a85a363-4c76-4b73-8532-ffe863948882_1628x972.png)

For more information about Reasoning LLMs, see my visual guide.

## Reasoning and Acting

Enabling reasoning behavior in LLMs is great but does not necessarily make it capable of planning actionable steps.

The techniques we focused on thus far either showcase reasoning behavior or interact with the environment through tools.

![](./pics/5e3d90c2-c007-4fef-a8df-176d68ae5fd6_1844x652.png)

Chain-of-Thought, for instance, is focused purely on reasoning.

One of the first techniques to combine both processes is called ReAct (Reason and Act). 10

![](./pics/ca0a3091-bcf9-4da6-9a28-242d82f12acf_1844x652.png)

ReAct does so through careful prompt engineering. The ReAct prompt describes three steps:

- Thought - A reasoning step about the current situation
- Action - A set of actions to execute (e.g., tools)
- Observation - A reasoning step about the result of the action

The prompt itself is then quite straightforward.

![](./pics/95450e98-4045-4fb6-b866-5aed129e5a7c_1404x824.png)

The LLM uses this prompt (which can be used as a system prompt) to steer its behaviors to work in cycles of thoughts, actions, and observations.

![](./pics/77b17db6-da65-4afb-a775-e6a939f1ea58_1900x1168.png)

It continues this behavior until an action specifies to return the result. By iterating over thoughts and observations, the LLM can plan out actions, observe its output, and adjust accordingly.

As such, this framework enables LLMs to demonstrate more autonomous agentic behavior compared to Agents with predefined and fixed steps.

## Reflecting

Nobody, not even LLMs with ReAct, will perform every task perfectly. Failing is part of the process as long as you can reflect on that process.

This process is missing from ReAct and is where Reflexion comes in. Reflexion is a technique that uses verbal reinforcement to help agents learn from prior failures. 11

The method assumes three LLM roles:

- Actor — Chooses and executes actions based on state observations. We can use methods like Chain-of-Thought or ReAct.
- Evaluator — Scores the outputs produced by the Actor.
- Self-reflection — Reflects on the action taken by the Actor and scores generated by the Evaluator.

![](./pics/b22cf4df-37b1-4359-8417-084a77248232_1176x588.png)

Memory modules are added to track actions (short-term) and self-reflections (long-term), helping the Agent learn from its mistakes and identify improved actions.

A similar and elegant technique is called SELF-REFINE, where actions of refining output and generating feedback are repeated. 12

![](./pics/36c8b4af-5ca1-46e9-a5b6-e5ff94c8e32a_1484x580.png)

The same LLM is in charge of generating the initial output, the refined output, and feedback.

![](./pics/6b713a88-5805-4e5b-984c-f377d2d59386_1736x652.png)

Annotated figure of the “SELF-REFINE: Iterative Refinement with Self-Feedback” paper.

Interestingly, this self-reflective behavior, both Reflexion and SELF-REFINE, closely resembles that of reinforcement learning where a reward is given based on the quality of the output.

# Multi-Agent Collaboration

The single Agent we explored has several issues: too many tools may complicate selection, context becomes too complex, and the task may require specialization.

Instead, we can look towards Multi-Agents, frameworks where multiple agents (each with access to tools, memory, and planning) are interacting with each other and their environments:

![](./pics/b028b7eb-eeec-492c-816b-1c0837be2b40_1228x716.png)

These Multi-Agent systems usually consist of specialized Agents, each equipped with their own toolset and overseen by a supervisor. The supervisor manages communication between Agents and can assign specific tasks to the specialized Agents.

![](./pics/a15cb88d-c059-41dc-b658-f643ad076588_1228x504.png)

Each Agent might have different types of tools available, but there might also be different memory systems.

In practice, there are dozens of Multi-Agent architectures with two components at their core:

- Agent Initialization — How are individual (specialized) Agents created?
- Agent Orchestration — How are all Agents coordinated?

![](./pics/17b03793-5c78-45d0-b79a-52901c288201_1228x652.png)

Let’s explore various interesting Multi-Agent frameworks and highlight how these components are implemented.

## Interactive Simulacra of Human Behavior

Arguably one of the most influential, and frankly incredibly cool, Multi-Agent papers is called “Generative Agents: Interactive Simulacra of Human Behavior”. 13

In this paper, they created computational software agents that simulate believable human behavior, which they call Generative Agents.

![](./pics/d427f53c-35b9-4253-aa2a-8cd566e8b129_1156x252.png)

The profile each Generative Agent is given makes them behave in unique ways and helps create more interesting and dynamic behavior.

Each Agent is initialized with three modules (memory, planning, and reflection) very much like the core components that we have seen previously with ReAct and Reflexion.

![](./pics/8a42fc17-5d98-40f4-a350-a2d4fe2f8890_1324x732.png)

The Memory module is one of the most vital components in this framework. It stores both the planning and reflection behaviors, as well as all events thus far.

For any given next step or question, memories are retrieved and scored on their recency, importance, and relevance. The highest scoring memories are shared with the Agent.

![](./pics/e0746e39-a6d5-4a5c-9336-cae884f250d7_1496x1356.png)

Annoted figure of the Generative Agents: Interactive Simulacra of Human Behavior paper.

Together, they allow for Agents to freely go about their behavior and interact with one another. As such, there is very little Agent orchestration as they do not have specific goals to work to.

![](./pics/ffdf51e4-c348-46a5-94ed-3c3d091da550_2536x1052.png)

Annotated image from the interactive demo.

There are too many amazing snippets of information in this paper, but I want to highlight their evaluation metric. 14

Their evaluation involved the believability of the Agent’s behaviors as the main metric, with human evaluators scoring them.

![](./pics/98b3af2a-bd4b-4d30-a83b-c9300c8df2ce_1076x716.png)

Annotated figure of the Generative Agents: Interactive Simulacra of Human Behavior paper.

It showcases how important observation, planning, and reflection are together in the performance of these Generative Agents. As explored before, planning is not complete without reflective behavior.

## Modular Frameworks

Whatever framework you choose for creating Multi-Agent systems, they are generally composed of several ingredients, including its profile, perception of the environment, memory, planning, and available actions. 15 16

![](./pics/16d08b46-3c57-434e-aa73-7a1e516305c7_1232x656.png)

Popular frameworks for implementing these components are AutoGen 17, MetaGPT 18, and CAMEL 19. However, each framework approaches communication between each Agent a bit differently.

With CAMEL, for instance, the user first creates its question and defines AI User and AI Assistant roles. The AI user role represents the human user and will guide the process.

![](./pics/aa8b7a80-9b4e-402b-a0da-b6ae21e8464a_1232x236.png)

After that, the AI User and AI Assistant will collaborate on resolving the query by interacting with each other.

![](./pics/6bcc2339-cf84-4099-915b-ccd1c7417ff9_1232x648.png)

This role-playing methodology enables collaborative communication between agents.

AutoGen and MetaGPT have different methods of communication, but it all boils down to this collaborative nature of communication. Agents have opportunities to engage and talk with one another to update their current status, goals, and next steps.

In the last year, and especially the last few weeks, the growth of these frameworks has been explosive.

![](./pics/ddc3ddb2-40f6-4e4a-b463-92bf902cda54_1044x700.png)

2025 is going to be a truly exciting year as these frameworks keep maturing and developing!

# Conclusion

This concludes our journey of LLM Agents! Hopefully, this post gives a better understanding of how LLM Agents are built.

To see more visualizations related to LLMs and to support this newsletter, check out the book I wrote on Large Language Models!

![](./pics/a0b260f5-da52-4186-bc06-fd22077b2737_590x768.jpeg)

Official website of the book. You can order the book on Amazon. All code is uploaded to GitHub.

1

Russell, S. J., & Norvig, P. (2016). Artificial intelligence: a modern approach. pearson.

2

Sumers, Theodore, et al. "Cognitive architectures for language agents." Transactions on Machine Learning Research(2023).

3

Schick, Timo, et al. "Toolformer: Language models can teach themselves to use tools." Advances in Neural Information Processing Systems 36 (2023): 68539-68551.

4

Qin, Yujia, et al. "Toolllm: Facilitating large language models to master 16000+ real-world apis." arXiv preprint arXiv:2307.16789(2023).

5

Patil, Shishir G., et al. "Gorilla: Large language model connected with massive apis." Advances in Neural Information Processing Systems 37 (2024): 126544-126565.

6

"Introducing the Model Context Protocol." Anthropic, www.anthropic.com/news/model-context-protocol. Accessed 13 Mar. 2025.

7

Mann, Ben, et al. "Language models are few-shot learners." arXiv preprint arXiv:2005.14165 1 (2020): 3.

8

Wei, Jason, et al. "Chain-of-thought prompting elicits reasoning in large language models." Advances in neural information processing systems 35 (2022): 24824-24837.

9

Kojima, Takeshi, et al. "Large language models are zero-shot reasoners." Advances in neural information processing systems 35 (2022): 22199-22213.

10

Yao, Shunyu, Zhao, Jeffrey, Yu, Dian, Du, Nan, Shafran, Izhak, Narasimhan, Karthik, and Cao, Yuan. ReAct: Synergizing Reasoning and Acting in Language Models. Retrieved from https://par.nsf.gov/biblio/10451467. International Conference on Learning Representations (ICLR).

11

Shinn, Noah, et al. "Reflexion: Language agents with verbal reinforcement learning." Advances in Neural Information Processing Systems 36 (2023): 8634-8652.

12

Madaan, Aman, et al. "Self-refine: Iterative refinement with self-feedback." Advances in Neural Information Processing Systems 36 (2023): 46534-46594.

13

Park, Joon Sung, et al. "Generative agents: Interactive simulacra of human behavior." Proceedings of the 36th annual acm symposium on user interface software and technology. 2023.

14

To see a cool interactive playground of the Generative Agents, follow this link: https://reverie.herokuapp.com/arXiv_Demo/

15

Wang, Lei, et al. "A survey on large language model based autonomous agents." Frontiers of Computer Science 18.6 (2024): 186345.

16

Xi, Zhiheng, et al. "The rise and potential of large language model based agents: A survey." Science China Information Sciences 68.2 (2025): 121101.

17

Wu, Qingyun, et al. "Autogen: Enabling next-gen llm applications via multi-agent conversation." arXiv preprint arXiv:2308.08155(2023).

18

Hong, Sirui, et al. "Metagpt: Meta programming for multi-agent collaborative framework." arXiv preprint arXiv:2308.00352 3.4 (2023): 6.

19

Li, Guohao, et al. "Camel: Communicative agents for" mind" exploration of large language model society." Advances in Neural Information Processing Systems 36 (2023): 51991-52008.
