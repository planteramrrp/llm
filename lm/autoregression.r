generate <- function(model, input, temperature = 0.8, eos){

	max_toks <- nrow(model $ Wpos)
	tokens <- input
	
	while( TRUE ){
		tail(tokens, max_toks) -> context
			
		transformer_forward(model, context) -> forward
		logits <- forward $ logits [nrow(forward $ logits), ]

		if(temperature <= 0){
			next_tok <- which.max(logits)
		} else {
			
			# randomize selection from temp

			scaled <- logits / temperature
			shifted <- scaled - max(scaled)
			chances <- exp(shifted) / sum(exp(shifted))
			next_tok <- sample.int(length(chances), size = 1, prob = chances)
		}	

		tokens <- c(tokens, next_tok)
		
		if(next_tok == eos) break
		cat(vocab $ id2word [next_tok], "")
	}
	
	tokens
}
