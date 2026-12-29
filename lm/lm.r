chat <- function(model, vocab, temperature = 0.8){
	file("stdin", "r") -> con
	on.exit(close(con))

	history <- c()
	eos <- vocab $ word2id ["eos"]

	# chat loop

	while( TRUE ){

		cat("\n>")
		readLines(con, n = 1) -> line

		formatted <- trimws(line)

		if(length(formatted) == 0) next
		if(formatted == "q") break

		ids <- encode(vocab, formatted)
	
		if(length(ids) == 0){
			cat("system: buzzword buzzword idk any of those words :3\n")
			next
		}

		# append to history and get latest context window

		history <- c(history, ids, eos)

		generate(model, tail(history, 64), temperature, eos ) -> out

	}
}
