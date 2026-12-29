softmax <- function(x){
	if(is.matrix(x)){
		shifted <- x - apply(x, 1, max)
		exp_x <- exp(shifted)
		return(exp_x / rowSums(exp_x))
	}

	exp_x <- exp(x - max(x))
	exp_x / sum(exp_x)
}

eta <- function(start, progress, total){
	as.numeric(difftime( Sys.time(), start, units = "secs") ) -> elapsed
	
	avg <- elapsed / progress
	avg * (total - progress)
}

epsilon <- 1e-6
