
# https://jalammar.github.io/illustrated-transformer/

transformer_init <- function(vocab, dim, n_layers, n_heads, tokens){
	head_dim <- dim / n_heads
	
	rand_mat <- function(nrow, ncol, scale = 0.02){
		matrix(rnorm(nrow * ncol, mean = 0, sd = scale), nrow = nrow, ncol = ncol)
	}

	model <- list(
		embeddings = rand_mat(vocab, dim),
		Wpos = rand_mat(tokens, dim),
		gamma = rep(1.0, dim),
		layers = vector("list", n_layers)
	)
	
	for( i in seq_len(n_layers) ){
		heads <- vector("list", n_heads)
		
		for( h in seq_len(n_heads) ){
			heads [[h]] <- list(
				WQ = rand_mat(dim, head_dim),
				WK = rand_mat(dim, head_dim),
				WV = rand_mat(dim, head_dim)
			)
		}
	
		model $ layers [[i]] <- list(
			gamma1 = rep(1.0, dim),
			gamma2 = rep(1.0, dim),
			WO = rand_mat(dim, dim),
			
			ffn = list(
				W1 = rand_mat(dim, 4 * dim),
				W2 = rand_mat(4 * dim, dim),
				b1 = rep(0.0, 4 * dim),
				b2 = rep(0.0, dim)
			),

			heads = heads
		)
	}

	model
}

transformer_forward <- function(model, tokens){
	
	n_tokens <- length(tokens)
	n_layers <- length(model $ layers)
	
	# embeddings + positional

	x <-  model $ embeddings [tokens, , drop = FALSE] + model $ Wpos [seq_len(n_tokens), , drop = FALSE]

	layer_cache <- vector("list", n_layers)
	
	for( i in seq_len(n_layers) ){
		layer_forward(model $ layers [[i]], x) -> layer
		layer $ out -> x

		layer_cache [[i]] <- layer $ cache
	}

	# normalize and get final probabilities

	rms_forward(x, model $ gamma) -> normalized
	logits <- normalized $ out %*% t(model $ embeddings)

	list(logits = logits,
	
	cache = list(
		tokens = tokens,
		layers = layer_cache,
		normalized = normalized $ cache
	))
}

transformer_backward <- function(dlogits, cache, model){
	
	cache $ tokens -> tokens
	n_tokens <- length(tokens)
	n_layers <- length(model $ layers)

	gradients <- list(
		embeddings = matrix(0.0, nrow = nrow(model $ embeddings), ncol = ncol(model $ embeddings)),
		Wpos = matrix(0.0, nrow = nrow(model $ Wpos), ncol = ncol(model $ Wpos)),
		gamma = rep(0.0, length(model $ gamma)),
		layers = vector("list", n_layers)	
	)

	cache $ normalized $ out -> normalized

	dlogits %*% model $ embeddings -> dx	
	gradients $ embeddings + (t(dlogits) %*% normalized) -> gradients $ embeddings
	
	rms_backward(dx, cache $ normalized) -> rms
	rms $ dx -> dx
	
	rms $ gradient_weights -> gradients $ gamma
	
	for( i in rev(seq_len(n_layers)) ){
		layer_backward(dx, cache $ layers [[i]], model $ layers [[i]]) -> layer
		layer $ dx -> dx
		layer $ gradients -> gradients $ layers [[i]]
	}

	gradients $ Wpos [seq_len(n_tokens), ] <- dx
	
	for( i in seq_len(n_tokens) ){
		id <- tokens[i]
		gradients $ embeddings[id, ] <- gradients $ embeddings[id, ] + dx[i, ]
	}

	gradients
}
