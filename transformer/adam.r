
# https://blog.csdn.net/DeepModel/article/details/159939231

adam_init <- function(model){
	zerolike <- function(x){
		if(is.list(x)) return(lapply(x, zerolike))
		if(is.array(x)) return(array(0.0, dim = dim(x)))
		rep(0.0, length(x))
	}

	list(
		t = 0L,
		m = zerolike(model),
		v = zerolike(model)
	)
}

adam_step <- function(gradients, state, model, lr = 1e-3, beta1 = 0.9, beta2 = 0.999, decay = 0.01){

	state $ t <- state $ t + 1L
	t <- state $ t

	bc1 <- 1 - beta1^t
	bc2 <- 1 - beta2^t
	
	update <- function(weights, gradients, m, v, decay_ok = TRUE){

		if(is.list(weights)){
			res_weights <- vector("list", length(weights))
			res_m <- vector("list", length(m))
			res_v <- vector("list", length(v))
	
			nms <- names(weights)	

			names(res_weights) <- nms
			names(res_m) <- nms
			names(res_v) <- nms

			for( k in seq_along(weights) ){

				name <- if(!is.null(nms) && nzchar(nms[k])) nms[k] else NULL
	
				can_decay <- decay_ok && (is.null(name) || !(name %in% c("b1", "b2", "gamma", "gamma1", "gamma2")))
				sub <- if(!is.null(name)) gradients [[name]] else if (k <= length(gradients)) gradients [[k]]

				if(is.null(sub)){
					res_weights [[k]] <- weights [[k]]
					res_m [[k]] <- m [[k]]
					res_v [[k]] <- v [[k]]
				} else {
					sub <- update(weights [[k]], sub, m [[k]], v [[k]], can_decay)
			
					res_weights [[k]] <- sub $ weights
					res_m [[k]] <- sub $ m
					res_v [[k]] <- sub $ v
				}
			}
			
			return(list(weights = res_weights, m = res_m, v = res_v))
		}

		m_new <- beta1 * m + (1 - beta1) * gradients
		v_new <- beta2 * v + (1 - beta2) * (gradients^2)
	
		projected_m <- m_new / bc1
		projected_v <- v_new / bc2

		if(decay_ok && decay > 0){
			weights <- weights * (1 - lr * decay)
		}
		
		weights_new <- weights - lr * projected_m / (sqrt(projected_v) + epsilon)
		list(weights = weights_new, m = m_new, v = v_new)
	}

	out <- update(model, gradients, state $ m, state $ v)
	
	state $ m <- out $ m
	state $ v <- out $ v

	list(model = out $ weights, state = state)
}
