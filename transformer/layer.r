
# https://jalammar.github.io/illustrated-transformer/

layer_forward <- function(layer, x){

	# pre norm

	rms_forward(x, layer $ gamma1)       -> rms1
	attention_forward(layer, rms1 $ out) -> attention

	x + attention $ out -> added
	
	rms_forward(added, layer $ gamma2) -> rms2
	ffn_forward(layer, rms2 $ out)     -> ffn

	added + ffn $ out -> out

	list(out = out, 
	
	cache = list(
		rms1 = rms1 $ cache, 
		rms2 = rms2 $ cache, 
		attention = attention $ cache, 
		ffn = ffn $ cache 
	))
}

layer_backward <- function(gradient_out, cache, layer){

	ffn_backward(gradient_out, cache $ ffn)       -> ffn_gradient
	rms_backward(ffn_gradient $ dx, cache $ rms2) -> rms2_gradient

	gradient_out + rms2_gradient $ dx -> dx_added

	attention_backward(dx_added, cache $ attention, layer)   -> attention_gradient
	rms_backward(attention_gradient $ dx, cache $ rms1) -> rms1_gradient

	rms1_gradient $ dx + dx_added -> dx

	list(dx = dx,
	
	gradients = list(
		gamma1 = rms1_gradient $ gradient_weights,
		gamma2 = rms2_gradient $ gradient_weights,

		ffn = list(
			W1 = ffn_gradient $ dW1,
			W2 = ffn_gradient $ dW2,
			b1 = ffn_gradient $ db1,
			b2 = ffn_gradient $ db2
		),

		WO = attention_gradient $ dWO,
		
		heads = attention_gradient $ heads
	))
}
