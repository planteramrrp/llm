train <- function(model, corpus, epochs = 10, context = 32, lr = 0.05, save = "data/transformer.rds", adam_state = adam_init(model), batches = 8L){

	n_total <- length(corpus)
	starts <- seq(1, n_total - context, by = context)

	start_time <- Sys.time()

	add_trees <- function(a, b){
		if(is.list(a)) return(Map(add_trees, a, b))
		a + b
	}

	scale_tree <- function(a, s){
		if(is.list(a)) return(lapply(a, scale_tree, s = s))
		a * s
	}

	ema_loss <- NULL
	
	for( epoch in seq_len(epochs) ){
		
		epoch_starts <- sample(starts)
		total_loss <- 0
		batch_loss <- 0
		gradients_accumulated <- NULL
	
		for( step in seq_along(epoch_starts) ){
			
			start <- epoch_starts[step]
	
			corpus[start:(start + context - 1)]   -> tokens
			corpus[(start + 1):(start + context)] -> target

			transformer_forward(model, tokens)                                -> forward_pass
			cross_entropy_loss(forward_pass $ logits, target)                 -> loss
			transformer_backward(loss $ dlogits, forward_pass $ cache, model) -> gradients

			# sgd_step(gradients, model, lr = lr) -> model
			# total_loss <- total_loss + loss $ loss
			# 
			# cat("Epoch", epoch, "Step", step, "Average Loss:", total_loss / step, "\n")

			# batching
		
			gradients_accumulated <- if(is.null(gradients_accumulated)) gradients else add_trees(gradients_accumulated, gradients)
			batch_loss <- batch_loss + loss $ loss
			total_loss <- total_loss + loss $ loss

			if(step %% batches == 0L || step == length(epoch_starts)){

				denom <- if(step %% batches == 0L) batches else (step %% batches)

				average_gradient <- scale_tree(gradients_accumulated, 1.0 / denom)

				# run adam
				
				adam_step(average_gradient, adam_state, model, lr = lr) -> adam
				model <- adam $ model
				adam_state <- adam $ state

				# calculate loss
		
				current_loss <- batch_loss / denom
				ema_loss <- if(is.null(ema_loss)) current_loss else 0.95 * ema_loss + 0.05 * current_loss

				cat("EMA Loss:", ema_loss, "\n")

				gradients_accumulated <- NULL
				batch_loss <- 0
			}

			cat("Epoch", epoch, "Step", step, "/", length(epoch_starts), "Average Loss:", total_loss / step, "\n")

		}

		saveRDS(model, save)

	}	

	model
}
