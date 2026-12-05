# Checks that two moons metrics files from the same seed report the same arena
# high-water mark, and that it lies inside the 256 KiB export arena.
function peak(line) {
    return match(line, /"arena_peak_bytes":[0-9]+\}$/) ? substr(line, RSTART + 19, RLENGTH - 20) : ""
}
FNR == 1 { runs[++files] = peak($0) }
END {
    ok = files == 2 && runs[1] != "" && runs[1] == runs[2] &&
         runs[1] + 0 > 0 && runs[1] + 0 <= 256 * 1024
    print (ok ? "PASS" : "FAIL"), "moons arena peak"
    exit !ok
}
