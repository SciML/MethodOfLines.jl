# What an output directory may keep between runs, shared by the runner and the reports.

using JSON

const PROFILED = ("discretize", "dae_problem", "mtkcompile", "ode_problem", "solve")
const PROFILE_SUFFIXES = (".txt", ".json", "-allocs.txt", "-rss.json", ".inprogress", "-skipped.txt")

# Hash of the names and contents of the source files among `paths` (files, or directories
# searched recursively); anything else, such as results written there, does not count.
function content_hash(root, paths)
    files = String[]
    for p in joinpath.(root, paths)
        isfile(p) && push!(files, p)
        isdir(p) && for (dir, _, names) in walkdir(p)
            append!(files, joinpath.(dir, names))
        end
    end
    filter!(endswith(r"\.(jl|sh|toml)"), files)
    return string(foldl((h, f) -> hash(read(f, String), hash(relpath(f, root), h)), sort(files); init = UInt(0)); base = 16)
end

# Everything a measurement depends on. `checkout` is the source under test, including the
# harness; `dev_paths` are further packages the environment tracks by path.
function run_identity(system; scale, checkout, project, dev_paths = String[], stack = "registered")
    sha = try
        readchomp(pipeline(`git -C $checkout rev-parse HEAD`; stderr = devnull))
    catch
        "unknown"
    end
    source = [content_hash(checkout, ["Project.toml", "src", "ext", "benchmark/corpus", "benchmark/weno"])]
    append!(source, (content_hash(p, ["Project.toml", "src", "ext"]) for p in sort(dev_paths)))
    manifest = something(Base.project_file_manifest_path(project), "")
    return Dict(
        "system" => system, "sha" => sha, "source" => join(source, "-"),
        "environment" => content_hash(dirname(project), filter(!isempty, [basename(project), basename(manifest)])),
        "julia" => string(VERSION), "scale" => string(scale), "stack" => stack,
        "threads" => join(
            (
                Threads.nthreads(:default), Threads.nthreads(:interactive),
                get(ENV, "OPENBLAS_NUM_THREADS", "unset"),
            ), ","
        ),
    )
end

# Julia flag for the current thread pools. Julia 1.10 rejects a zero interactive count.
function thread_flag(default = Threads.nthreads(:default), interactive = Threads.nthreads(:interactive))
    return interactive > 0 ? "--threads=$default,$interactive" : "--threads=$default"
end

# Keep `files` only when resuming the run recorded in `record`; otherwise remove them.
function claim!(record, files, identity; resume)
    mkpath(dirname(abspath(record)))
    keep = resume && isfile(record) && JSON.parsefile(record) == identity
    keep || foreach(f -> rm(f; force = true), files)
    open(io -> JSON.print(io, identity), record, "w")
    return
end

# Keep the result file `out` only when resuming the run that wrote it, as recorded inside it:
# the same path may since have been given to another system.
function claim_results!(out, identity; resume)
    resume && isfile(out) && result_identity(JSON.parsefile(out)) == identity || rm(out; force = true)
    return
end
result_identity(result) = get(get(result, "meta", Dict()), "identity", nothing)

# Profiles, completion and crash markers of `system` in `dir`.
claim_profiles!(dir, system, identity; resume) = claim!(
    joinpath(dir, "$system.profile-identity"),
    [joinpath(dir, "$system-$ph$suffix") for ph in PROFILED for suffix in PROFILE_SUFFIXES],
    identity; resume
)

# A result worth keeping on retry: it exists and recorded no errors.
complete_result(out) = isfile(out) && isempty(JSON.parsefile(out)["errors"])

# An unchanged retry keeps the first successful timing.
function write_result(out, result)
    complete_result(out) || open(io -> JSON.print(io, result, 1), out, "w")
    return
end

# Results reported together must differ only in the system (`nothing`: unrecorded).
function check_workloads(identities)
    workloads = unique(i === nothing ? nothing : filter(p -> first(p) != "system", i) for i in identities)
    length(workloads) <= 1 || error(
        "results come from different workloads (source, environment, scale or threads) or record none; ",
        "rerun those systems or use a new output directory"
    )
    return
end
