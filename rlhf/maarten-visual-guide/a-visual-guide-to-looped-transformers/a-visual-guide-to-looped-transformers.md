# A Visual Guide to Looped Transformers

### Exploring Large Language Models that loop!

Improving the performance of LLMs has typically been through two types of scaling laws. Either you would increase the size of the model (e.g., adding more layers) or you would improve the reasoning capabilities of the model (e.g., write longer and/or better chains of thoughts).

The open-source domain is now bringing attention to a third approach with the release of two models, Inkling 2 Mini 1 from Thinking Machines Lab and GLM-5.4 2 from Z.ai (not yet open-weights but hopefully soon).

Both models are built around looped transformers.

![Full top-to-bottom architectures of Inkling 2 Mini and GLM-5.4](./pics/18a2012d-36c5-47df-8dfe-4fa34a69a023_2912x2904.png "Full top-to-bottom architectures of Inkling 2 Mini and GLM-5.4")

With looped transformers, instead of passing a token through a sequence of unique decoder layers, they loop over a stack of decoders several times.

Subscribe to receive new posts on AI and the books: Hands-On LLMs& An Illustrated Guide to AI Agents

I had a fun time exploring these architectures and thought it would be helpful to some of you to understand how they work and what makes looped transformers so special. In this guide, we explore them with over 30 custom visuals!

Let’s start from the beginning and explore how looped transformers work ;)

# What Is a Looped Transformer?

To understand looped transformers, we first need to explore a standard decoder-only transformer. After your prompt is tokenized and the tokens are embedded, they flow through several stacks of unique decoder layers.

![Standard decoder-only transformer where N unique layers run strictly once](./pics/185b6871-97a7-4cad-b27e-60317478902f_2912x2088.png "Standard decoder-only transformer where N unique layers run strictly once")

Every decoder has its own weights and runs one after the other in a sequence. This has been a great method to scale your model. If you want more parameters, then simply add more layers!

We can unroll this stack of decoder layers to showcase how they process information one at a time. Each decoder takes the hidden state from the previous layer, refines it using its own unique weights, and passes the updated state forward.

![Unrolling a standard transformer horizontally shows individual decoders with unique weights refining the hidden state](./pics/41ba1880-2c9c-4be3-899b-2aa5f96b13c8_2912x1064.png "Unrolling a standard transformer horizontally shows individual decoders with unique weights refining the hidden state")

However, stacking layers does not come for free. If we stack too many decoders, then that will simply require too much VRAM to use. Too few decoders and the model isn’t all that performant.

![Shallow stacks lack sequential depth while deep unique stacks overflow VRAM](./pics/9d9454bf-961e-45b0-a303-fd51602864c5_2912x1688.png "Shallow stacks lack sequential depth while deep unique stacks overflow VRAM")

This puts scaling in a difficult position. If we keep on adding decoder layers, then it will be hard to run. On the other hand, if we reduce the number of layers, the performance will decrease.

A looped transformer essentially solves both problems. It splits the same stack of decoder layers into three groups:

- Prelude -- Early non-looped decoders
- Core -- A middle stack of looped decoders that repeats `R` times
- Coda -- Late non-looped decoders

Imagine you have a model with 8 decoder layers that has the following components:

- Prelude (2 layers)
- Core (4 layers)
- Coda (2 layers)

If you were to visualize how a single forward pass would flow through the model, it would look a bit like this:

![An 8-layer looped transformer splits decoders into Prelude (1 to 2), looped Core (3 to 6 repeated 3x), and Coda (7 to 8), shown rolled and unrolled](./pics/cc0abae5-269d-40ca-88d0-0d5c22a86bbb_2912x2296.png "An 8-layer looped transformer splits decoders into Prelude (1 to 2), looped Core (3 to 6 repeated 3x), and Coda (7 to 8), shown rolled and unrolled")

As you can see, all three stages are regular decoders. The difference lies in how many times a given decoder is being executed. The outer decoders run only once while the middle decoders are looped. Keeping those outer layers unlooped tends to result in a better balance between speed and performance. 3

Specifically:

- Early layers (prelude) -- Handle encoding the input information.
- Middle layers (core) -- Handle repeatedly refining the hidden states across loops.
- Late layers (coda) -- Handle turning the refined state into the next-token prediction.

As such, the four decoders within each loop are executed one by one as a regular transformer would. The decoder weights stay fixed while the hidden state evolves on every loop.

![Unrolling three loops through Decoders 3 to 6 shows fixed core weights refining hidden states from h0 to h3](./pics/7bd21827-e4f5-415a-901a-f0bc9e6b0acc_2912x1120.png "Unrolling three loops through Decoders 3 to 6 shows fixed core weights refining hidden states from h0 to h3")

This looping behavior reminds me quite a bit of Recurrent Neural Networks (RNN). An RNN loops horizontally across sequence time, updating one hidden state token by token.

A looped transformer still processes tokens in parallel through self-attention, but loops vertically across decoder depth instead.

![RNNs recur horizontally across token time while looped transformers recur vertically across decoder depth](./pics/f1a54b51-4be3-447c-aca4-a9b411d93549_2912x1560.png "RNNs recur horizontally across token time while looped transformers recur vertically across decoder depth")

Looped transformers are not a free lunch though! Looping a stack of decoders three times still requires three times the compute of running that stack once.

This creates a trade-off worth considering. Although looping saves parameter memory (VRAM), it does not save on the raw compute. As such, looped transformers shine when memory is the bottleneck. You can then still scale the model by introducing more unique decoder layers within the core for instance.

Interestingly, this means that if you have fixed VRAM, you can get better performance with a looped transformer since the stored decoders can be used multiple times.

When you have fixed FLOPs(compute), a regular transformer tends to be better. Although a looped model will use the same number of decoder steps, it has fewer decoders than a regular model. As such, the regular model will have more total unique parameters.

![Looping wins under fixed VRAM by reusing decoders, while standard models win under fixed FLOPs with more unique decoders](./pics/511ee86e-b5e0-403e-b14c-db87400cf9fa_2912x1312.png "Looping wins under fixed VRAM by reusing decoders, while standard models win under fixed FLOPs with more unique decoders")

# Latent Reasoning

Now that we have looped decoders, let’s take a look at what actually happens during those loops. Why would we want to use the same decoders to loop several times?

The reason has mostly to do with latent reasoning. We have seen over and over that more (and better) reasoning tends to lead to a better answer. Scaling reasoning can be done in three ways:

- Chain-of-Thought -- Increase the number of reasoning tokens that are generated before the final answer.
- Reasoning in Latent Space -- Use latent vectors as a proxy for reasoning and scale the hidden states.
- Looped Transformer -- Loop over decoders to spend more compute on processing the input

![Comparing Chain-of-Thought, Coconut continuous vectors, and looped transformer depth](./pics/3efcad95-6643-4ef1-b65a-cec881945c3b_2912x1568.png "Comparing Chain-of-Thought, Coconut continuous vectors, and looped transformer depth")

Chain-of-Thought scales by increasing the sequence of tokens that the model generates while approaches that focus on reasoning in latent space (like Coconut 4) feed continuous hidden states as the next input embeddings. In contrast, looped transformers keep the sequence length fixed and iterate inside a single token step instead.

So... What happens inside the hidden state across those repeated loops?

Research showed that these loops behave like iterative refinement algorithms (5, 6, and 7). They let the attention and feed-forward layers weigh the context several times to continuously sharpen the next-token distribution.

![Each repeated loop through the core decoders refines hidden states and sharpens next-token probability mass](./pics/b22fffa5-a160-45da-9754-d2101e5dbe96_2912x1608.png "Each repeated loop through the core decoders refines hidden states and sharpens next-token probability mass")

In this example, Loop 1 going through a set of decoders still spreads out the probabilities across different tokens. Confidence is relatively low. However, as it does more loops, the confidence of the model on the answer gets much higher. It is essentially as if you were adding more decoders to refine the answer!

Although this can improve performance, it essentially does nothing for the knowledge in the model’s parameters. After all, the model does not get bigger. As such, there is a split between knowledge capacity and knowledge manipulation.

![Looping leaves closed-book fact recall flat while steadily improving multi-step manipulation](./pics/9f25cc31-4653-4051-a22d-a50eb4dd7559_2912x1264.png "Looping leaves closed-book fact recall flat while steadily improving multi-step manipulation")

Although extra loops are great for performance, it does not add memorized facts that you would normally have if you increase the total number of parameters. As a result, knowledge-based benchmarks, like SimpleQA, do not benefit from using looping. Looping really shines in tasks where it needs to manipulate the knowledge instead.

What makes looping particularly interesting is that you can decide how many times to loop a given set of decoders (the Core). Essentially, it gives you a way to scale test-time compute by simply looping more often.

![One frozen 24-layer checkpoint scales from 24 to 60 layers at test time using the same stored weights in VRAM](./pics/45446be6-a45b-49ff-9738-787f7f4f09e8_2912x1536.png "One frozen 24-layer checkpoint scales from 24 to 60 layers at test time using the same stored weights in VRAM")

Another neat benefit from having looping behavior is that you can use it to exit early on tokens that are very easy to predict. There are often these boilerplate words in texts like “the” and “this” that the model doesn’t have to spend much time thinking on. What looping allows, is to stop the loops early when it is confident about its prediction. This was explored in papers like ACT 8, Ouro 9, and Mixture-of-Recursions(MoR) 10.

![Dynamic per-token routers let easy prompt tokens exit after Loop 1 while harder positions loop deeper](./pics/0d252810-3b7f-47f9-8d77-926375be1ca8_2912x1504.png "Dynamic per-token routers let easy prompt tokens exit after Loop 1 while harder positions loop deeper")

Easy prompt tokens leave after a single loop, while harder positions keep iterating through the shared looped decoders before producing the final answer.

# The Loop

It seems straightforward to just loop a set of decoders a couple of times and call it a day. But, as expected, it is not as straightforward.

A big disadvantage of naively looping decoders is exploding activations. When you loop decoder sets, the activation of the hidden states can compound quite quickly. As a consequence, the hidden state will slowly drift out of distribution. After all, a regular model was trained with a single sequence. Looping will destabilize this stream of updating hidden states.

![Connecting raw looped decoder outputs back into the input causes activation magnitudes to blow up](./pics/74614b30-90eb-45d4-a684-7fbbdf602bc3_2912x1056.png "Connecting raw looped decoder outputs back into the input causes activation magnitudes to blow up")

In 2025, Geiping et al. popularized something called an “anchor”. 11 This anchor uses the output of the Prelude (early decoders) at the start of every loop so that the hidden states would be kept grounded. Re-injecting the Prelude’s output helps to stabilize small models.

![Re-injecting the Prelude output at each loop keeps hidden states bounded and anchored to the prompt](./pics/c0ef65b8-5cf7-4cb7-b0e9-3b38c0f5caa0_2912x1152.png "Re-injecting the Prelude output at each loop keeps hidden states bounded and anchored to the prompt")

This was not a perfect solution though. There is still a certain amount of “shock” the later layers would experience without stabilizing what happens during those loops.

## Inkling 2 Mini

Inkling 2 Mini builds on this Prelude-restart idea to cross the loop.

To understand how its loops share information, we first need one recent building block called Block Attention Residuals(Block AttnRes). 12

In a regular transformer, every decoder has a residual connection ( `+` ) that adds its input directly to the output hidden state produced by the same decoder. This connection allows the gradients to more easily flow through the model without changing too much. However, deep enough layers will eventually dilute the early outputs.

Attention residuals are a different way of handling those residual connections. Instead of simply adding previous outputs together with equal weight, each decoder uses softmax attention to weigh them. Using a learned query vector, it checks earlier hidden states and computes per-token attention weights to decide how much of each earlier output to keep.

This can become expensive quite quickly doing this for every single decoder. Instead, Block Attention Residuals group decoders into blocks and only perform this weighing for every block rather than every decoder.

![Standard per-decoder residual addition compared with Block AttnRes softmax attention across decoder blocks](./pics/d46f4cf3-806e-4cc3-9f59-0eef0ebdd275_2912x1552.png "Standard per-decoder residual addition compared with Block AttnRes softmax attention across decoder blocks")

Inkling 2 Mini loops its middle 12 decoders (Core) three times and uses Block Attention Residuals to pass information from one loop to the next.

Similar to Prelude anchoring, every loop starts fresh from the Prelude output instead of taking the raw final output of the previous loop. The difference is how information from the previous loop enters: as Loop 1 runs, Block Attention Residuals saves the output of each decoder block. When Loop 2 runs, those saved block outputs from Loop 1 pass sideways into every looped decoder rather than being added once before the loop starts.

![Every loop in Inkling 2 Mini starts from the Prelude output while saved Block Attention Residual outputs pass sideways into the next loop](./pics/3d5fbf05-1711-4d03-8f59-483b2e0f6ba4_2912x1184.png "Every loop in Inkling 2 Mini starts from the Prelude output while saved Block Attention Residual outputs pass sideways into the next loop")

Inside each looped decoder, the model does not merge those saved outputs into a single shared vector. Instead, each decoder blends its current hidden state ( `x` ) with the previous loop’s saved block outputs ( `m` ) separately for Q, K, V, and the Mixture of Experts block.

Each of those four paths has its own low-rank gate (rank-64). Every gate starts closed in training and opens slowly as the model learns how much information of the previous loop it needs.

![Inkling 2 Mini blends the current hidden state with prior-loop outputs through four separate rank-64 gates for Q, K, V, and Mixture of Experts](./pics/2341cf0f-0bc4-4d26-8537-015e97df2c16_2912x1192.png "Inkling 2 Mini blends the current hidden state with prior-loop outputs through four separate rank-64 gates for Q, K, V, and Mixture of Experts")

You can find a number of computations within each gate. It first compresses both hidden states ( `x` and `m` ) down to keep the parameters small. It then projects them back up into two control vectors ( `f` and `g` ). These control vectors are essentially what control the closing and opening of the gates by mixing the inputs: `(1 - f)x + gm` .

At the start of training, `f` and `g` are 0, so the gate starts closed ( `1x + 0m = x` ) and no prior-loop information is passed. This prevents “activation shock” and allows the model to gradually open up those gates to blend the current hidden state with the previous loop’s information.

![Inside one rank-64 low-rank gate: compressing x and m to compute f and g, then mixing them per channel as (1 - f)x + gm](./pics/f1b0cf7a-c730-48e4-942e-4b3596b8d064_2912x792.png "Inside one rank-64 low-rank gate: compressing x and m to compute f and g, then mixing them per channel as (1 - f)x + gm")

There is a good reason why you would give the Mixture of Experts block its own separate gate. When a router sees similar hidden states across different loops, it tends to pick the same exact experts every time. By giving the Mixture of Experts block its own gate, the input changes between loops, which in turn activates different experts.

![A separate MoE gate shifts the router input between loops so each loop activates different experts](./pics/40083763-1184-4944-a794-d09320e2e313_2912x1472.png "A separate MoE gate shifts the router input between loops so each loop activates different experts")

## GLM-5.4

GLM-5.4 takes a different approach in crossing this loop.

Instead of using the prelude’s output, they leverage small gates that decide how much the hidden state of a given token gets updated. These are called Per-Token Update Gates and work dynamically based on the loop it is in. In Loop 1, the context is slowly built up with minor changes to the hidden states whereas later loops allow for bigger changes on harder problems.

![GLM-5.4 uses per-token update gates that write conservatively on Loop 1 and open wider on difficult tokens in Loop 2](./pics/547f5690-9014-4051-9bfd-908be0766846_2912x1168.png "GLM-5.4 uses per-token update gates that write conservatively on Loop 1 and open wider on difficult tokens in Loop 2")

All three approaches (Prelude anchoring, Block Attention Residuals with low-rank gates, and per-token update gates) solve the same type of problem. Without them, more loops would eventually push the activations completely out of distribution. The idea is that some type of regulation (in this case anchoring or gating), will eventually push the hidden states toward a better state. A paper that is a worthwhile read is Deep Equilibrium Models that explored this idea of a target (a given hidden state) and increasing number of layers as a way to slowly reach that point. 13

![Unregulated loops diverge out of distribution while anchored or gated loops spiral onto a stable fixed point](./pics/e497634e-38c2-428e-b78b-b866da76d37b_2912x1616.png "Unregulated loops diverge out of distribution while anchored or gated loops spiral onto a stable fixed point")

Once those step sizes shrink close to zero, the representation has converged on the answer and further loops add little change.

Putting all three approaches side-by-side makes the differences clear:

![Comparing Prelude anchoring, Inkling 2 Mini Block AttnRes with rank-64 gates, and GLM-5.4 per-token update gates](./pics/fd07941e-69e6-4f8d-9b44-5e58f2d705ab_2912x1168.png "Comparing Prelude anchoring, Inkling 2 Mini Block AttnRes with rank-64 gates, and GLM-5.4 per-token update gates")

# KV Cache

Even after stabilizing those activations and MoE routing, there is still one major bottleneck when using looped transformers, namely the KV-caching.

Regular transformers speed up generation by caching the Key and Value tensors so that past tokens never have to be recomputed. However, in a looped transformer, the hidden state changes on every loop through the looped decoders. This means that every loop produces different Keys and Values.

As a result, storing a separate cache per loop would require quite a bit of memory!

![Storing a separate full KV cache per loop multiplies long-context memory by the loop count](./pics/54f5bf0a-7698-4fe6-abb4-80f88b2ee4db_2912x1464.png "Storing a separate full KV cache per loop multiplies long-context memory by the loop count")

With a short prompt length, this is of course not much of a problem. Both Inkling 2 Mini and GLM-5.4, however, have 1 million context windows! So tripling a KV-cache of 1 million tokens would not be the nicest thing to do memory-wise...

## Inkling 2 Mini

Thinking Machines Lab uses hybrid attention to reduce the KV cache size to compensate for those multiple loops. In each loop, only 2 layers of global attention are used whereas 10 layers of local attention (sliding window at 1,024 tokens) do much of the processing.

With a 5:1 local-to-global attention, the Per-Loop KV cache does not have to be as big compared to using global attention in every single layer.

![Inkling 2 Mini keeps separate per-loop KV caches affordable using 10 local 1,024-token layers and 2 global layers per loop](./pics/1a6411cc-1388-4de4-8645-6173a33d67f9_2912x1264.png "Inkling 2 Mini keeps separate per-loop KV caches affordable using 10 local 1,024-token layers and 2 global layers per loop")

## GLM-5.4

Unlike Inkling 2 Mini, GLM-5.4 combines Multi-head Latent Attention (MLA) and DeepSeek Sparse Attention (DSA) inside its attention layers. Moreover, it is a much deeper model with 28 layers to loop in its Core compared to the 12 layers of Inkling 2 Mini. Storing a separate global cache for each loop across all 28 layers gets expensive quickly.

Instead of storing two global KV caches, they used a hybrid cache where Loop 2 reuses Loop 1 directly. On Loop 2, the model reads both the compressed global KV cache and the exact indices for the DSA attention generated in Loop 1. This prevents any re-indexing, which can be costly. Then, Loop 2 writes its own KV entries in a local sliding window, so that only recent tokens will need to be added.

![Loop 2 in GLM-5.4 reuses Loop 1 sparse global KV and DSA indices while writing fresh KV only in a local sliding window](./pics/e096e207-ea8a-4f20-9a55-4b1fe6824d8e_2912x1272.png "Loop 2 in GLM-5.4 reuses Loop 1 sparse global KV and DSA indices while writing fresh KV only in a local sliding window")

The underlying idea here is that the KV caches across loops overlap. That allows Loop 2 to only add a small local sliding window of KV memory instead of needing to duplicate the entire global cache. That local window matters in practice: reusing Loop 1’s cache on its own hurts quality because nearby tokens need updated Keys and Values, whereas pairing it with a small per-loop local window recovers most of that drop [3].

It helps to put them side-by-side to understand the differences and why they work so well:

![Comparing naive full caches, Inkling 2 Mini's 5:1 per-loop caches, and GLM-5.4's shared global plus local cache](./pics/a10a6670-996f-41a6-8d01-590fe828d056_2912x1184.png "Comparing naive full caches, Inkling 2 Mini's 5:1 per-loop caches, and GLM-5.4's shared global plus local cache")

## Other Approaches

Other recent designs push KV reduction even further. Mixture-of-Recursions (MoR)[10] caches Keys and Values only for tokens routed to deeper loops, while NVIDIA Dory1.0-4B 14 retains only the last loop’s KV cache so memory stays flat across one, two, or four loops.

![Comparing MoR token-selective KV slots against NVIDIA Dory1.0-4B last-loop-only flat KV memory](./pics/375d05ff-62ff-41f3-828d-f1cbf50e05b3_2912x1328.png "Comparing MoR token-selective KV slots against NVIDIA Dory1.0-4B last-loop-only flat KV memory")

Both approaches keep the KV cache small. Mixture-of-Recursions needs additional slots only for tokens that stay in the loop, while Dory1.0-4B simply drops the earlier caches.

# Training

With “shock-free” loops and efficient KV caches, we are quite far already on our Looped Transformers journey! However, one piece of the puzzle is still missing, namely training.

How do you actually train a looped transformer?

## Inkling 2 Mini

Thinking Machines Lab trained Inkling 2 Mini entirely from the ground up. Before training, they zero-initialized the rank-64 gates we covered before. Then, during training, the gates gradually open so that looping does not “shock” the model.

After pre-training the model this way, they actually removed a significant amount of experts (going from 384 down to 128). The goal was to create a smaller model that was just as capable as the teacher, but just faster. To heal this pruning behavior, they used 1 trillion distillation tokens (from the teacher). Finally, they ended with Supervised Fine-tuning and Reinforcement Learning as you would normally do with post-training.

![Inkling 2 Mini training pipeline: zero-init gates, expert pruning, distillation, and SFT plus RL](./pics/48f098e6-fb3c-4074-872b-3f2984b4a23f_2912x664.png "Inkling 2 Mini training pipeline: zero-init gates, expert pruning, distillation, and SFT plus RL")

## GLM-5.4

GLM-5.4 actually avoided pre-training a looped model from scratch entirely!

Instead, they started from an already trained GLM-5 checkpoint. This model has 78 layers and during training, they chose to loop the middle 28 layers. By continuing the training from a base, much of the expensive pre-training has already been done. As we explored previously, looping is mostly helpful to boost performance, not knowledge. So it seems that they took this quite literally and moved looping to later stages in training.

By looping those middle 28 layers, the model’s effective layers increased from 78 to 106 layers. In practice, however, both models have the same number of actual layers (both 78).

![GLM-5.4 continued training pipeline adapting a pre-trained 78-layer GLM-5 checkpoint into a 106-effective-layer looped model](./pics/6063ae48-cbe2-4674-bda5-895d440b5ad3_2912x704.png "GLM-5.4 continued training pipeline adapting a pre-trained 78-layer GLM-5 checkpoint into a 106-effective-layer looped model")

# Conclusion

After 30 or so figures, let’s see what we got out of these looped transformers.

Inkling 2 Mini being open-weight makes it especially interesting since you can just open it and see inside what is happening. Although the model has 24 decoder layers, since the Core is looped three times, it effectively uses 48 layers. Interestingly, it uses the same amount of layers as its non-looped sibling, Inkling 2 Small which has almost 600B parameters and a depth of 48 layers!

![Complete Inkling 2 Mini blueprint reaching 48 effective layers from 24 stored decoders](./pics/5208f701-5266-43a5-9c76-d128841d6e0d_2912x2144.png "Complete Inkling 2 Mini blueprint reaching 48 effective layers from 24 stored decoders")

In contrast, GLM-5.4 can be compared to what is essentially the same sort of architecture, namely GLM-5 Base. Although it keeps the 78 layers, it loops the middle layers (the Core) twice which increases the effective layers to 106. Hopefully, they release the weights soon for everyone to look at ;)

![Complete GLM-5.4 blueprint extending the 78-layer GLM-5 backbone to 106 effective layers](./pics/8f6958f8-8083-40c4-a495-aae60f7a3b0c_2912x2144.png "Complete GLM-5.4 blueprint extending the 78-layer GLM-5 backbone to 106 effective layers")

What makes looping so exciting is that it does not replace the old scaling laws that we had (see A Visual Guide to Reasoning LLMs) but instead introduces a new scaling law of sorts, simply increasing the number of loops.

Looped transformers increase performance without needing more VRAM, which is especially helpful for the many out there with limited VRAM!

To see more visualizations like these and to support this newsletter, check out the book we wrote on AI Agents!

![Cover of An Illustrated Guide to AI Agents, showing a leaping dolphin](./pics/8d61a69a-95d2-4b6a-8933-a8c66124ee15_520x683.webp "Cover of An Illustrated Guide to AI Agents, showing a leaping dolphin")

Official website of the book. You can order the book on Amazon. All code is uploaded to GitHub.

1

Thinking Machines Lab. “Inkling 2 Mini.”Thinking Machines Lab(2026).

2

Z.ai. “GLM-5.4: Toward Generalized Coding with Our First Loop Transformer.” Z.ai Blog (2026).

3

Ekbote, Chanakya, et al. “How to Loop Your Transformer: Loop Scaling, Specialization, and Parallel Inference.” arXiv preprint arXiv:2610.40325 (2026).

4

Hao, Shibo, et al. “Training Large Language Models to Reason in a Continuous Latent Space.” arXiv preprint arXiv:2412.06769 (2024).

5

Giannou, Angeliki, et al. “Looped Transformers as Programmable Computers.” arXiv preprint arXiv:2301.13196 (2023).

6

Yang, Liu, et al. “Looped Transformers are Better at Learning Learning Algorithms.” arXiv preprint arXiv:2311.12424 (2023).

7

Fan, Ying, et al. “Looped Transformers for Length Generalization.” arXiv preprint arXiv:2409.15647 (2024).

8

Graves, Alex. “Adaptive Computation Time for Recurrent Neural Networks.” arXiv preprint arXiv:1603.08983 (2016).

9

Zhu, Rui-Jie, et al. “Scaling Latent Reasoning via Looped Language Models.” arXiv preprint arXiv:2510.25741 (2025).

10

Bae, Sangmin, et al. “Mixture-of-Recursions: Learning Dynamic Recursive Depths for Adaptive Token-Level Computation.” arXiv preprint arXiv:2507.10524 (2025).

11

Geiping, Jonas, et al. “Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach.” arXiv preprint arXiv:2502.05171 (2025).

12

Kimi Team, et al. “Attention Residuals.” arXiv preprint arXiv:2603.15031 (2026).

13

Bai, Shaojie, J. Zico Kolter, and Vladlen Koltun. “Deep Equilibrium Models.” arXiv preprint arXiv:1909.01377 (2019).

14

Fishman, Maxim, et al. “Dory1.0-4B: A Looped Normalized-GPT.” arXiv preprint arXiv:2611.03998 (2026).

Thats really valuable, super simple ways to explain complex topics

The router picking the same experts on every loop surprised me, then felt obvious. Same weights, nearly the same input, so why would it choose differently? Also, 30+ custom visuals is a silly amount of work and it shows. I'm learning to draw what small networks do, so I'm curious: do you start from the mechanism, or from the thing people usually get wrong?
