tokenize <- function(input){
	text <- tolower(input)
	
	matches <- gregexpr("[a-z0-9]+(?:'[a-z]+)?|[.,!?;:\\-\"()]", text, perl = TRUE)
	unlist(regmatches(text, matches))
}

vocab_init <- function(corpus){
	id2word <- corpus
	word2id <- seq_along(id2word)
	
	names(word2id) <- id2word

	list( word2id = word2id, id2word = id2word )
}

encode <- function(vocab, text){
	toks <- tokenize(text)
	ids <- vocab $ word2id [toks]
	ids[!is.na(ids)]
}

decode <- function(vocab, ids){
	toks <- vocab $ id2word [ids]
	paste(toks, collapse = " ")
}
