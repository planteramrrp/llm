cross_entropy_loss <- function(logits, targets){
		
	n_tokens <- nrow(logits)
	
	# softmax

	logits_shift <- logits - apply(logits, 1, max)
	exp_logits <- exp(logits_shift)
	chances <- exp_logits / rowSums(exp_logits)

	target_chances <- chances [cbind(seq_len(n_tokens), targets)]
	-mean(log(target_chances + 1e-12)) -> loss
	
	dlogits <- chances
	dlogits [cbind(seq_len(n_tokens), targets)] <- dlogits [cbind(seq_len(n_tokens), targets)] - 1.0
	dlogits <- dlogits / n_tokens
	
	list(loss = loss, dlogits = dlogits)
}
