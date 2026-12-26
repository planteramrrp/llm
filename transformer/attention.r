
# https://jalammar.github.io/illustrated-transformer/

source("common.r")

attention_forward <- function(layer, x){

	heads <- length(layer $ heads)

	outputs <- vector("list", heads)
	head_cache <- vector("list", heads)

	for( i in seq_len(heads) ){

		head <- layer $ heads [[i]]

		q <- x %*% head $ WQ
		k <- x %*% head $ WK
		v <- x %*% head $ WV

		chances <- softmax( (q %*% t(k)) / sqrt(ncol(WQ)) )
		z <- chances %*% v
	
		outputs [[i]] <- z

		head_cache [[i]] <- list(q = q, k = k, v = v, chances = chances)
	}
	
	do.call(cbind, outputs) -> concat
	concat %*% WO -> out

	list(out = out, cache = list( heads = head_cache, x = x, concat = concat ))

}

attention_backward <- function(){


}
