#!/usr/bin/Rscript

# https://arxiv.org/pdf/1411.2738

source("common.r")

commandArgs(trailingOnly = TRUE) -> args
if(length(args) == 0) 
	stop("No input provided.\nUsage: wtv.r <corpus>")

#########################################

scan(args[1], what="", sep="\n") -> data
corpus <- unique(data)

ids <- match(data, corpus)


lr = 0.05
epochs = 128
dimensions = 16
window = 2
vocab = length(corpus)
tokens = length(ids)


# W1 <-  matrix(	runif(vocab * dimensions, -0.5, 0.5) / dimensions,
# 				nrow = vocab,
# 				ncol = dimensions)

W1 <- readRDS("data/embeddings.rds")

W2 <-  matrix(	runif(vocab * dimensions, -0.5, 0.5) / dimensions,
				nrow = dimensions,
				ncol = vocab)

rownames(W1) <- corpus


train <- function(target, context){

	h <- matrix( W1[target, ], nrow=1 )
	u <- softmax(h %*% W2)

	# error
	
	e <- u
	e[1, context] <- e[1, context] - 1

	# backpropagation	

	t(h) %*% e 	-> dW2
	e %*% t(W2)	-> dh

	# h : output of W1 layer

	W2 - dW2 * lr		   ->> W2
	W1[target, ] - dh * lr ->> W1[target, ]

	-log(u[1, context] + 1e-10)	-> loss

	loss

}

start_time <- Sys.time()
last_loss <- 1000

# skip gram

for(epoch in 1:epochs){
	loss = 0
	pairs = 0

	cat("[")

	last_ck <- 0

	for( i in 1:tokens ){
		target <- ids[i]
		
		# set up window

		start <- max(1, i - window)
		end   <- min(tokens, i + window)

		for( j in start:end ){
			if( i == j ) next
		
			context <- ids[j]
			
			res <- train(target, context)
			loss <- loss + res

			pairs <- pairs + 1
		}

		# logging progress
		
		if(i >= (last_ck + tokens/80)){
			cat("=")	
			last_ck <- i
		}

	}

	cat("] ETA:", eta(start_time, epoch, epochs), "s \n")
	cat("Epoch ", epoch, " Mean Loss: ", loss/pairs, "\n")

	saveRDS(W1, file="data/embeddings.rds")


	if(loss/pairs <= 3 || last_loss - loss/pairs <= 0.0001) break
	last_loss = loss/pairs
}
