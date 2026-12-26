softmax <- function(x){
	exp_x <- exp(x - max(x))
	exp_x / sum(exp_x)
}

eta <- function(start, progress, total){
	as.numeric(difftime( Sys.time(), start, units = "secs") ) -> elapsed
	
	avg <- elapsed / progress
	avg * (total - progress)
}

epsilon <- 1e-6
