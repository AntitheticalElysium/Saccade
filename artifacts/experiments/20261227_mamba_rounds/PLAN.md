# Would Mamba gain from asking its memory again, once it has heard the answer?

**For:** the user and Codex. 27 December 2026, before any result. The agent isn't touched, and nothing runs on the graphics card.

**The user's question.** Mamba asks its memory once per step. Why, and could successive questions help its general inference, apart from localisation, as they help the denoiser?

**Known before this.** On 25 December we kept one round because depth would come for free: "what was recalled is in the belief, and the belief asks again at the next step". It never did. The question is formed in Mamba's first three layers, and the answers enter above them (`hears.py`: with two entirely different pasts, its question is the same
to the last bit). So Mamba has never been able to follow up on an answer, in the same step or later.

## The test

- **Claim.** In our worlds, a question that has heard the first answers finds something the same question can't find without them.
- **Rivals.** (a) Any extra question helps as much: it is their number that counts, not their order. (b) The gain comes from a second look at the belief, not from the memory.
- **Measured on** the finished Craftax agent with the shared memory (`20261227_ap1_shared`, last checkpoint), frozen. Its 144 held-out worlds: 84 to fit the readers, 12 to stop them, 48 read once. A world and its partner (Codex's pairs) stay on the same side.
- **The reader.** Four more questions, in the agent's own form (`asking.Question`), put by Mamba before its sixth layer to the memories it may ask today (all moments of its world before the present stretch of 64 steps). What they bring corrects the agent's forecast of the next reward, through a small network that starts at zero.

| Reader | Its questions are formed from |
|---|---|
| **follow-up** | the stream before the sixth layer, which has heard the first answers, now and in earlier steps |
| **deaf** | the same stream, computed without any answer |
| **no memory** | nothing: the same small network sees the belief alone |

Same size, same first weights, same samples for all three.

- **Read:** the loss on the next reward, late in a world (Codex's definition), and on its events: hits, wakings that pay. In brackets, the 95% interval over worlds. And the follow-up reader with another world's memory.
- **The claim falls** if follow-up isn't better than deaf, late in a world. **If deaf isn't better than no memory,** the first four questions already get out of the past what one-step forecasts can use.

**What it can't say.** Whether the agent would learn to use a second round: in December small readers on frozen features promised 4 to 7 times what the agent then did. Nor what it is worth for choices whose outcome comes many steps later, since the only thing read here is the next reward.
