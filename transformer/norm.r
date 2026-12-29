
# https://blog.csdn.net/shizheng_Li/article/details/145830637
# https://un.csdn.net/b6t8a7muoz
# https://arxiv.org/pdf/1910.07467

rms_forward <- function(x, gamma){

	rms <- sqrt( rowMeans(x^2) + epsilon )
	normalized <- x / rms
	
	out <- sweep(normalized, 2, gamma, "*")

	list(out = out, 
		
	cache = list( 
		out = out,
		x = x, 
		normalized = normalized, 
		rms = rms, 
		gamma = gamma 
	))
}

rms_backward <- function(gradient_out, cache){

	cache $ rms         -> rms
	cache $ normalized 	-> normalized
	cache $ gamma       -> gamma

	gradient_weights <- colSums(gradient_out * normalized)
	projected_input  <- sweep(gradient_out, 2, gamma, "*")

	(projected_input - rowMeans(projected_input * normalized) * normalized) / rms -> dx

	list(dx = dx, gradient_weights = gradient_weights)
}
