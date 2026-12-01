# Checks the per-layer INT8 error array in two moons metrics files from the same seed.
function layers(line) {
    return match(line, /"layers":\[[^]]*\]/) ? substr(line, RSTART, RLENGTH) : ""
}
FNR == 1 { runs[++files] = layers($0) }
END {
    ok = files == 2 && runs[1] != "" && runs[1] == runs[2]
    n = ok ? split(runs[1], entries, /\},?\{?/) - 1 : 0
    for (i = 1; ok && i <= n; i++) {
        e = entries[i]
        sub(/.*\{/, "", e)
        ok = e ~ /^"max_abs_error":[0-9]+[.][0-9]+,"rms_error":[0-9]+[.][0-9]+$/
        split(e, v, /[:,]/)
        ok = ok && v[4] + 0 > 0 && v[4] + 0 <= v[2] + 0
    }
    ok = ok && n == 3
    print (ok ? "PASS" : "FAIL"), "moons layer metrics"
    exit !ok
}
