# Evaluate deterministic Leiden partitions for a fixed, weighted training graph.
args <- commandArgs(trailingOnly = TRUE)
if (!requireNamespace("igraph", quietly = TRUE)) {
  stop("spatial_leiden requires the R igraph package")
}
edges <- read.table(args[1], sep = "\t")
n <- as.integer(args[3])
seed <- as.integer(args[4])
graph <- igraph::make_empty_graph(n, directed = FALSE)
graph <- igraph::add_edges(graph, as.vector(t(as.matrix(edges[, 1:2]))))
cache <- new.env()
fit <- function(resolution, offset = 0L) {
  set.seed(seed + offset)
  as.integer(igraph::membership(igraph::cluster_leiden(
    graph, objective_function = "modularity", weights = edges[[3]],
    resolution = resolution, n_iterations = 3L
  ))) - 1L
}
remember <- function(resolution) {
  key <- format(resolution, digits = 12)
  if (!exists(key, envir = cache, inherits = FALSE)) {
    assign(key, fit(resolution), envir = cache)
  }
  get(key, envir = cache, inherits = FALSE)
}
if (args[5] == "auto") {
  grid <- c(.025, .05, .1, .2, .35, .5, .75, 1, 1.5, 2.25, 3.5)
  counts <- function(x) length(unique(remember(x)))
  vapply(grid, counts, integer(1))
  for (target in 3:6) {
    for (attempt in 1:5) {
      options <- sort(as.numeric(ls(cache)))
      sizes <- vapply(options, counts, integer(1))
      if (target %in% sizes) break
      crossing <- which(head(sizes, -1) < target & tail(sizes, -1) > target)
      if (!length(crossing)) break
      ix <- crossing[1]
      remember(mean(options[c(ix, ix + 1L)]))
    }
  }
  values <- sort(as.numeric(ls(cache)))
  sizes <- vapply(values, counts, integer(1))
  matching <- lapply(3:6, function(target) {
    group <- values[sizes == target]
    if (length(group)) group[ceiling(length(group) / 2)] else numeric(0)
  })
  grid <- unique(c(unlist(matching), values[which.min(sizes)], values[which.max(sizes)]))
} else {
  grid <- as.numeric(strsplit(args[5], ",", fixed = TRUE)[[1]])
}
rows <- lapply(grid, function(value) c(value, remember(value), fit(value, 1L)))
write.table(do.call(rbind, rows), args[2], sep = "\t", quote = FALSE,
            row.names = FALSE, col.names = FALSE)
