# AI Reflection Midpoint

## Phase1

Tobias Barcik K12337466
Nicola-Anastasia Steopan K12213554

Reflect on the experience with AI

For Phase I, we had to answer the question "How does the model behave?". As the AI-aided pair, GenerativeAI was an active part of our project and it can be seen in some of our plots and interpretations.

We did some brainstorming with LLMs and I can say it got pretty overwhelming, pretty fast. We started with an idea and as we were "talking" and "talking" with the LLM, we got more ideas about which plots to use and which metrics to compare and it made us feel like everything can be done in a day. However, when we actually wanted to start the project, we did not know where to even start! There were so many implementations we could do, but some of them were showing the same result with a different visualisation. After analysing each part, we could see that most of the plots were "useless" or not enough to prove what we wanted to prove.

This leads me to another problem, some LLMs take a specific route when solving a task and if you don't pay attention and investigate everything on your own, you will end up with a project that makes no sense or claims things in a strongly matter, as a fact, when there is not enough evidence to support the statement. This led to additional work, especially when dealing with code. We had to spend a lot of our time trying to understand what the LLM was doing and where it would modify our code. Sometimes the modifications were useless and led to even more frustration and work.

The claims that seem so valid can lead to a false sense of security, where you feel like everything can be done really easily and all you need to do is click or prompt something like “Please do the next part too” and the next and so on. Moreover, when you have the finished project, you will realise you have no actual knowledge of your projects. I do think that something like this might have happened with our team too. For some parts of the project, I do think the Human-only pair might have a better understanding than the AI-aided pair. Conversely, I also think the AI-aided pair managed to gain some extra information about the dataset and visualisation than the Human-only.  

As the main difference to the human-only pair was the much broader investigation of the problem - the ai-pair had a much larger number of plots with realy specific use-case behind it, showing exactly one claim the AI wanted to support. Much of the AI analysis was done beforehand and based on claim and asumption, visualization were created which supported the claim or refute the claim. The Non-AI pair had a much different approach, thinking about the visualization more of like an investigation tool. Much less claims where produced adhoc, but the strategy was to create viz-tool to produce claims, which then could be further investigated with another visualization.

So main approach for the two pair was:

AI-Pair:
Analysis of Data --> Claims & Assumption --> Visualizations --> Proof or Disprove

Human-Pair:
Ideas --> Visualizations --> Claims & Assumption --> Further Analysis --> Proof or Disprove

This actually shifted the role of visualization in the project. For the AI-pair the visualization was more of a tool to proof or disprove an already formed hypothesis while for the Human-Pair visualization had more of a role to explore the data and find possible patterns to form claims, which than could be further analyzed.

Therefore, GenerativeAI can be a useful tool when used accordingly. However, everything needs to be taken with a grain of salt and you, as the human, have to make the actual connections between what works and what doesn’t.

## Phase 2

Florian Ploder k12209427
Noah Pichler k12011672

### Approach

In Phase 1 we noticed that working with the LLM without a clear plan quickly led to too many ideas and too little focus. For the second phase we therefore wanted to give the GenAI-supported exploration a clearer goal from the start. We chose an approach inspired by spec-driven development. Before anything gets implemented, it has to be written down in a specification, so the LLM has a clear target to work towards and we keep control over what is built.

We started from the results of Phase 1 and the visualization techniques introduced in the lecture. Then we went back and forth with an LLM over several iterations to develop a spec sheet ([ai-interactions/phase2.md](ai-interactions/phase2.md)). The result was four hypotheses, each covering a different part of the model's behaviour and each paired with concrete visualization techniques to test it. Based on this spec, all visualizations were implemented in a semi-automated way. The code was written by the AI over multiple turns ("vibe coding"), while we reviewed the results and steered the process.

One observation from writing the spec was how differently the suggestions from each side were treated. We adopted many of the methods the LLM proposed, but we deliberately rejected two kinds. The first kind were methods we did not know beforehand, because we could not judge what meaningful insight they would give us. The second kind were methods the LLM suggested while it also preferred other methods for the same task. Our own suggestions, on the other hand, were accepted by the LLM almost without question. So the LLM did not act as a critical reviewer of our ideas. To be fair, we also never explicitly asked it to take that role, but it shows that the critical thinking still had to come from us.

### What Helped

**Brainstorming and catching pitfalls.** As in Phase 1, the LLM was very good at producing ideas and hypotheses quickly. Beyond that, it also helped us avoid common mistakes in the analysis pipeline. It pointed out issues such as class imbalance between the groups we compared, missing baselines for the attribution methods, and possible confounds that could explain a result in a different way. Some of these we might have overlooked on our own.

**Building the toolbox and comparing methods.** Phase 2 required a large set of explainability techniques: Integrated Gradients (IG), LIME, KernelSHAP and probing classifiers on the model's internal representations. With the help of the AI, all of these were implemented in a short amount of time. This made it possible to compare several attribution methods against each other instead of relying on just one, which turned out to be central to our analysis. We believe the non-AI pair would have had trouble doing this within the given time.

**Refining our own interpretation.** The LLM was most useful for interpreting plots once we had already formed our own reading. In that situation it helped us sharpen the interpretation, notice details we had missed, and phrase our findings more precisely.

### What Hurt

**Problems already known from Phase 1.** Several issues from Phase 1 showed up again despite the more structured approach. The LLM still produced more ideas than we needed, which led to several plots showing essentially the same thing. It also tended to make claims that were stronger than the evidence in the plots supported. Finally, the generated code was long and hard to change, so we again lost a good part of the ownership and understanding of our own code.

**Misread plots.** When the LLM interpreted a plot on its own, its reading was often wrong or oversimplified. A clear example is the comparison of Integrated Gradients, LIME and KernelSHAP for hypothesis H1 (see [phase2.md](ai-interactions/phase2.md), Sections 2.1–2.2). The AI concluded that the methods simply disagree with each other, which would make the attributions unreliable. The real picture was more nuanced. Within a group the methods did agree. The sign flip between the groups was not a sign that the model or the methods were failing. Instead, it pointed to a different source of error depending on the group. We only found this by looking at the results ourselves.

**Contradictions.** Different LLMs often gave contradicting answers to the same question. Even the same LLM sometimes contradicted itself across turns or after a question was slightly rephrased. As a result, we could not trust any single answer without checking it ourselves.

**Inconsistent plots.** The non-AI pair mostly used existing, well-tested packages for their visualizations. We tended to let the AI implement everything from scratch. This made our plots less consistent with each other in style, scales and conventions, which makes them harder to compare and read side by side.

**Visualization as an afterthought.** Looking back, we focused very strongly on the techniques and on the problems we wanted to show, but hardly paid attention to the visualization itself. The plot types were more or less chosen by the AI at random. We rarely asked whether a different type of chart would show the result more clearly, even though that is the core of a visualization project.

### AI vs. Non-AI

The basic difference in workflow between the two pairs was the same as in Phase 1 (see above):

- AI-Pair: Analysis of Data --> Claims & Assumption --> Visualizations --> Proof or Disprove
- Human-Pair: Ideas --> Visualizations --> Claims & Assumption --> Further Analysis --> Proof or Disprove

In Phase 2 the spec-driven approach made this difference even more visible. Our hypotheses were fixed before a single plot existed, so the visualizations served mainly to confirm or reject claims that were already formulated. This also explains why we paid so little attention to the choice of plot types: the visualization was seen as a means to an end, not as a tool for discovery. The non-AI pair, in contrast, kept using visualization as an exploration tool. They first looked at the data, then formed claims based on what they saw, and then investigated those claims further.

It is worth noting that the findings also differed between individual team members, not only between the two pairs. Since every one of us took a rather broad approach to the analysis, each person ended up looking at different aspects of the model and arrived at different results. This was not caused by whether AI was used or not, but simply by how wide the space of possible analyses was.
