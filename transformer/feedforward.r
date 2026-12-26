
https://cs231n.stanford.edu/handouts/linear-backprop.pdf

ffn_forward <- function(layer, x){

	layer $ ffn $ W1 -> W1
	layer $ ffn $ W2 -> W2
	layer $ ffn $ b1 -> b1
	layer $ ffn $ b2 -> b2

	z <- sweep(x %*% W1, 2, b1, "+")
	h <- pmax(0, z)

	sweep(h %*% W2, 2, b2, "+") -> out
	
	list(out = out, cache = list( ffn = layer $ ffn, z = z, h = h, x = x))
}

ffn_backward <- function(gradient_out, cache){

	colSums(gradient_out) 				 -> db2
	t(cache $ h) %*% gradient_out 		 -> dW2
	gradient_out %*% t(cache $ ffn $ W2) -> dh
	
	dh * (cache $ z > 0) -> dz

	colSums(dz) -> db1
	t(cache $ x) %*% dz -> dW1
}
