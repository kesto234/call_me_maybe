#Call me maybe - Project map (Provisory)

## Phase 1:
1. Initialise project directory using uv init and uv add <dependencies>
	and start the makefile (run over making macros and cmds for makefile since
	we are rusty in this regard)

2. Read in prompts and functionnames and definitions from function_calling_test.json
and function_defintions.json
	- take into consideration the implementation of pydantic for data types'
		validations and error handling in general

3. Check that the output of the respective module functions involving prompts
	and function names are well processed

## Phase 2: Tokenise and encoding the prompts

1. Tokenise the prompts, suitable for BPE; check if there is a necessity for
	this to be done manually or does the llm wrapper provide wrapper functions
	prompt sentence --> list of tokens

2. Encode tokens using "encode()" from the wrapper module. **check a trial
	list of encoded tokens** to get a better idea of what is going on.
	a list of type torch.tensor should be retrieved


## Phase 3: Understanding use of logits and creating the constrained environment for logit generations

### Criteria for output logits
1. the llm has to abide to a JSON formatted output
2. Output tokens also have to be in compliance with the expected output data
	[
		{ "prompt": "What is the sum of 2 and 3",
		  "name": "fn_addnumbers()",
		  "parameters":
						{
						 "a": 2,
						 "b": 3
						}
		}
	]

**This is current progress and some little helpers can be the following:**

	1. Check the vocab to path file
		- try loading vocab.json, and analyse like 20 entries
	2. build id --> strings a couple of times from vocab.json to get familiar with it
	3. understand how to use numpy for a more accelerated framework instead of
		plain, coded and unassisted logic


**Claude suggestions how frameworks that can be accelerated**

The following can be achieved using numpy

1. Mask and pick: make "allowed" the length of logits, not of vocab.json, as they can differ.
  Also check "allowed.any()" first; if nothing is allowed, "argmax" can silently be set to zero

2. Build maks once and reuse them:

	digit_mask = np.zeros(n_logits, dtype=bool)
	digit_mask[digits_ids] = True #digits found once, at startup
	allowed = digit_mask | end_mask #combining masks is very cheap

	This matters mostly for strings where every token is allowed. Looping through
	150k Tokens at once everytime is expensive and needs to avoided

3. Small allowed sets: skip the mask
	for function names, only a few tokens are valid, so consider only those
	best = allowed_ids[int(np.array[allowed_ids])] #allowed_ids: np.array of ints

4. Log probabilities, for scoring names

	shifted = logits - logits.max()
	log_probs = shifted - np.log(np.exp(shifted).sum())


Where numpy won't help much:

	Since most of the runtime will probably be by the model itself, which numpy
	can't really touch, to reduce that:

	- skip the model when only one token is allowed;
		just append it, take "fn_g" for exampls, there may be only one possible
		name left

	- never generate the fixed json parts. Append their token_ids directly.
	- Keep the prompt short, since every call reprocesses the whole sequence

***Time the model calls and simply the whole masking process separately using
	time.perf_counter()***


