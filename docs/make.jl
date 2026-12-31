using Documenter, DeepAR

makedocs(sitename="DeepAR.jl", modules=[DeepAR], checkdocs=:none,
    format=Documenter.HTML(prettyurls=get(ENV, "CI", "false") == "true"),
    pages=["Home" => "index.md"])

deploydocs(repo="github.com/josemanuel22/DeepAR.jl.git", devbranch="main")
