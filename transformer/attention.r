
# https://jalammar.github.io/illustrated-transformer/

attention_forward <- function(layer, x){

	heads <- length(layer $ heads)

	outputs <- vector("list", heads)
	head_cache <- vector("list", heads)

	for( i in seq_len(heads) ){

		head <- layer $ heads [[i]]

		q <- x %*% head $ WQ
		k <- x %*% head $ WK
		v <- x %*% head $ WV

		scores <- (q %*% t(k)) / sqrt(ncol(q))

		# masking

		scores[upper.tri(scores)] <- -1e9

		chances <- softmax(scores)
		z <- chances %*% v
	
		outputs [[i]] <- z

		head_cache [[i]] <- list(q = q, k = k, v = v, chances = chances)
	}
	
	do.call(cbind, outputs) -> concat
	concat %*% layer $ WO -> out

	list(out = out, 

	cache = list( 
		heads = head_cache, 
		x = x, 
		concat = concat 
	))

}

attention_backward <- function(gradient_out, cache, layer){

	cache $ x       -> x
	cache $ concat -> concat

	length(layer $ heads) -> heads

	ncol(x) / heads -> dhead
	
	t(concat) %*% gradient_out     -> dWO
	gradient_out %*% t(layer $ WO) -> dconcat
	
	dx <- matrix(0.0, nrow = nrow(x), ncol = ncol(x))
	head_gradients <- vector("list", heads)

	for( i in seq_len(heads) ){
		
		layer $ heads [[i]] -> head
		cache $ heads [[i]] -> head_cache

		columns <- ((i - 1) * dhead + 1):(i * dhead)

		dconcat[, columns, drop = FALSE]  -> dz
		dz %*% t(head_cache $ v)       -> dchances
		t(head_cache $ chances) %*% dz -> dv
		
		head_cache $ chances * (dchances - rowSums(dchances * head_cache $ chances)) -> dscores
		dscores[upper.tri(dscores)] <- 0
		dscores <- dscores / sqrt(dhead)
	
		dscores %*% head_cache $ k    -> dq
		t(dscores) %*% head_cache $ q -> dk
		
		head_gradients [[i]] <- list(
			WQ = t(x) %*% dq,
			WK = t(x) %*% dk,
			WV = t(x) %*% dv
		)

		dx + (dq %*% t(head $ WQ)) + (dk %*% t(head $ WK)) + (dv %*% t(head $ WV)) -> dx

	}

	list(
		dx = dx, 
		dWO = dWO, 
		heads = head_gradients
	)
}
