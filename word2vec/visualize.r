# R -f will not allow running this
# open REPL load this and call plot_near

readRDS("embeddings.rds") -> W1

plot_near <- function(target, W = W1, top = 20){

	# find cosine similar values

	vec <- W[target, ]
	proximity <- (W %*% vec) / (sqrt(rowSums(W^2)) * sqrt(sum(vec^2)))
	proximity <- order(proximity, decreasing = TRUE)[1:(top + 1)]
	
	# PCA 

	near <- W[proximity, ]
	prcomp(near, center = TRUE, scale. = TRUE)$x[, 1:2] -> coords
	
	plot(	coords,
			pch = 19,
			col = c("red", rep("yellow", top)),
			xlab = "PC1",
			ylab = "PC2",
			main = paste("Neighbours of ", target))

	text(	coords,
			labels = rownames(coords),
			pos = 3,
			cex = 0.8,
			col = c("red", rep("black", top)))

	zm()
}

library(zoom)
