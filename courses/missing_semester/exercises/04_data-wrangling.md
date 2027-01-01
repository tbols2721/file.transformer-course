# 04: Data Wrangling — exercises and worked solutions

> [from docs] Exercise quotations: Anish Athalye, Jon Gjengset, Jose Javier Gonzalez Ortiz, MIT Missing Semester, 2020, CC BY-NC-SA 4.0. [Attribution and changes](../README.md#attribution-and-licence).

**Program additions:** every explanation, solution, limitation and run transcript below. The quotations retain original wording; only local link destinations change. Nested questions are kept together. Upstream Jekyll comments were not visible exercises and are excluded.

[Lecture](../lectures/04_data-wrangling.md) · [Map](../MAP.md) · [Run conventions](../README.md#running-the-exercises-and-drills)

## Exercise 1

> 1. Take this [short interactive regex tutorial](https://regexone.com/).

**Program solution — limited (unverified portions below).** Offline regex lesson: `.` matches a character, `[ab]` a set, `+` one or more, `*` zero or more, `^`/`$` boundaries, and parentheses capture. Anchor whole records when substring matches would be wrong. The exercise below contrasts an accepted record with a near miss.

**Limitation (unverified):** The external interactive tutorial is replaced by this offline lesson and regex drills; its web completion is not claimed.

[Runnable script](../solutions/04_data-wrangling/04-01.sh). Inspect it first; the launcher creates a temporary work directory and HOME, then removes them. Variables `$COURSE` and `$PY` name the local course and Python interpreter.

[run here] From the repository root:

```bash
bash courses/missing_semester/solutions/run.sh 04-01
```

Executed body:

```bash
printf 'aaa
aab
baaa
' | grep -E '^a+$'
printf 'user=alice id=7
' | sed -E 's/^user=([^ ]+) id=([0-9]+)$/\2,\1/'
```

[run here] Captured stdout (exit 0):

```text
aaa
7,alice
```

## Exercise 2

> 2. Find the number of words (in `/usr/share/dict/words`) that contain at
>    least three `a`s and don't have a `'s` ending. What are the three
>    most common last two letters of those words? `sed`'s `y` command, or
>    the `tr` program, may help you with case insensitivity. How many
>    of those two-letter combinations are there? And for a challenge:
>    which combinations do not occur?

**Program solution — solved.** Lowercase first, select three a characters with intervening text, reject possessives, then count two-letter suffixes. Ties are sorted alphabetically. The bundled Debian dictionary gives a reproducible result; dictionary editions change counts. The Python solution also enumerates every absent pair, completing the challenge.

[Runnable script](../solutions/04_data-wrangling/04-02.sh). Inspect it first; the launcher creates a temporary work directory and HOME, then removes them. Variables `$COURSE` and `$PY` name the local course and Python interpreter.

[run here] From the repository root:

```bash
bash courses/missing_semester/solutions/run.sh 04-02
```

Executed body:

```bash
tr '[:upper:]' '[:lower:]' <"$COURSE/assets/words" | grep -E 'a.*a.*a' | grep -v "'s$" >selected
wc -l <selected
sed -E 's/.*(..)$/\1/' selected | sort | uniq -c | sort -k1,1nr -k2,2 | head -3
"$PY" "$COURSE/solutions/04_data-wrangling/words.py" "$COURSE/assets/words"
```

[run here] Captured stdout (exit 0):

```text
854
    101 an
     63 ns
     54 as
words: 854
top three: [('an', 101), ('ns', 63), ('as', 54)]
distinct endings: 112
absent combinations: 564
ab af ai aj ao ap aq au av aw bb bc bd be bf bg bh bi bj bk bl bm bn bp bq br bs bt bu bv bw bx by bz cb cc cd cf cg ch ci cj cl cm cn co cp cq cr cu cv cw cx cy cz db dc dd df dg dh di dj dk dl dm dn dp dq dr dt du dv dw dx dy dz eb ec ef eg eh ei ej ek el em en eo ep eq et eu ev ew ex ey ez fb fc fd fe ff fg fh fi fj fk fl fm fn fo fp fq fr fs fu fv fw fx fy fz gb gc gd gf gg gh gi gj gk gl gm gn go gp gq gr gt gu gv gw gx gy gz hb hc hd hf hg hh hi hj hk hl hm hn hp hq hr ht hu hv hw hx hy hz ib id if ig ih ii ij ik il im iq ir iu iv iw ix iy iz jb jc jd je jf jg jh ji jj jk jl jm jn jo jp jq jr js jt ju jv jw jx jy jz kb kc kd ke kf kg kh kj kk kl km kn ko kp kq kr kt ku kv kw kx ky kz lb lc ld lf lg lh li lj lk ll lm ln lo lp lq lr lt lu lv lw lx lz mb mc md mf mg mh mi mj mk ml mm mn mp mq mr mt mu mv mw mx my mz nb nc nf nh nj nk nl nm nn no np nq nr nu nv nw nx ny nz ob oc od oe of og oh oi oj ok ol om op oq ot ou ow ox oy oz pb pc pd pe pf pg pi pj pk pl pm pn po pp pq pr pt pu pv pw px pz qa qb qc qd qe qf qg qh qi qj qk ql qm qn qo qp qq qr qs qt qu qv qw qx qy qz rb rc rf rg rh rj rl rm rn rp rq rr rt ru rv rw rx rz sb sc sd sf sg sj sk sl sn sp sq sr ss sv sw sx sz tb tc td tf tg ti tj tk tl tm tn to tp tq tr tu tv tw tx tz ub uc ud uf ug uh ui uj uk ul um un uo up uq ur uu uv uw ux uy uz vb vc vd ve vf vg vh vi vj vk vl vm vn vp vq vr vs vt vu vv vw vx vy vz wb wc wd we wf wg wh wi wj wk wl wm wn wo wp wq wr ws wt wu wv ww wx wy wz xa xb xc xd xe xf xg xh xi xj xk xl xm xn xo xp xq xr xs xt xu xv xw xx xy xz yb yc yd ye yf yg yh yi yj yk yl ym yn yo yp yq yr yt yu yv yw yx yy yz zb zc zd ze zf zg zh zj zk zl zm zn zo zp zq zr zs zt zu zv zw zx zy zz
```

## Exercise 3

> 3. To do in-place substitution it is quite tempting to do something like
>    `sed s/REGEX/SUBSTITUTION/ input.txt > input.txt`. However this is a
>    bad idea, why? Is this particular to `sed`? Use `man sed` to find out
>    how to accomplish this.

**Program solution — solved.** The shell truncates the output file before starting sed, so sed reads an empty input. Any program using the same redirection is affected. GNU `sed -i` writes a replacement through a temporary file; `-i.bak` retains the original.

[Runnable script](../solutions/04_data-wrangling/04-03.sh). Inspect it first; the launcher creates a temporary work directory and HOME, then removes them. Variables `$COURSE` and `$PY` name the local course and Python interpreter.

[run here] From the repository root:

```bash
bash courses/missing_semester/solutions/run.sh 04-03
```

Executed body:

```bash
printf 'cat
' >input.txt
sed s/cat/dog/ input.txt >input.txt
wc -c input.txt
printf 'cat
' >input.txt
sed -i.bak s/cat/dog/ input.txt
cat input.txt input.txt.bak
```

[run here] Captured stdout (exit 0):

```text
0 input.txt
dog
cat
```

## Exercise 4

> 4. Find your average, median, and max system boot time over the last ten
>    boots. Use `journalctl` on Linux and `log show` on macOS, and look
>    for log timestamps near the beginning and end of each boot. On Linux,
>    they may look something like:
>    ```
>    Logs begin at ...
>    ```
>    and
>    ```
>    systemd[577]: Startup finished in ...
>    ```
>    On macOS, [look
>    for](https://eclecticlight.co/2018/03/21/macos-unified-log-3-finding-your-way/):
>    ```
>    === system boot:
>    ```
>    and
>    ```
>    Previous shutdown cause: 5
>    ```

**Program solution — limited (unverified portions below).** Use `journalctl --list-boots` to locate boot IDs; for offsets 0 through -9 collect the final `Startup finished in ... = ...s` total rather than adding kernel/userspace components twice. If a duration contains minutes convert them to seconds. Median is the midpoint after sorting. The supplied numeric fixture exercises aggregation without pretending it is this laptop’s boot history.

**Limitation (unverified):** Ten readable boots were not available in the isolated environment. Fixture statistics are not measurements of system boot time. Reader collection command: `journalctl -b -1 -o cat --no-pager | grep "Startup finished"`, repeat for each boot.

[Runnable script](../solutions/04_data-wrangling/04-04.sh). Inspect it first; the launcher creates a temporary work directory and HOME, then removes them. Variables `$COURSE` and `$PY` name the local course and Python interpreter.

[run here] From the repository root:

```bash
bash courses/missing_semester/solutions/run.sh 04-04
```

Executed body:

```bash
# The 5 s bound covers journalctl and its process group; a descendant that detaches and holds the pipe can outlast it.
if timeout --kill-after=1 5 journalctl --list-boots --no-pager 2>&1 | sed -n '1,8p'; then
    :
else
    status=$?
    printf 'Host boot journal unavailable (exit %s); continuing with the synthetic exercise fixture.\n' "$status" >&2
fi
printf 'Boot statistics below use the synthetic fixture, not host measurements.\n'
"$PY" "$COURSE/solutions/04_data-wrangling/boot_stats.py" "$COURSE/assets/boot-times.txt"
```

[run here] Captured stdout (exit 0):

```text
Hint: You are currently not seeing messages from other users and the system.
      Users in groups 'adm', 'systemd-journal' can see all messages.
      Pass -q to turn off this notice.
IDX BOOT ID                          FIRST ENTRY                 LAST ENTRY
-64 43d29489271e45b8a620ddee0fd62872 Sat 2026-10-03 10:55:59 CDT Sat 2026-10-03 11:12:09 CDT
-63 1e7bbd0a0a08403eb1688cef0201e8f7 Sat 2026-10-03 11:13:05 CDT Sat 2026-10-03 18:14:53 CDT
-62 aab0b2e8e2d54f17a441209fc7ee94c7 Sat 2026-10-03 18:21:26 CDT Tue 2026-10-06 08:16:13 CDT
-61 3d560082a33940319a95412bed1d7c91 Tue 2026-10-06 08:22:28 CDT Tue 2026-10-06 08:29:05 CDT
Boot statistics below use the synthetic fixture, not host measurements.
boots: 10 mean: 5.95 median: 6.05 max: 10.0
```

## Exercise 5

> 5. Look for boot messages that are _not_ shared between your past three
>    reboots (see `journalctl`'s `-b` flag). Break this task down into
>    multiple steps. First, find a way to get just the logs from the past
>    three boots. There may be an applicable flag on the tool you use to
>    extract the boot logs, or you can use `sed '0,/STRING/d'` to remove
>    all lines previous to one that matches `STRING`. Next, remove any
>    parts of the line that _always_ varies (like the timestamp). Then,
>    de-duplicate the input lines and keep a count of each one (`uniq` is
>    your friend). And finally, eliminate any line whose count is 3 (since
>    it _was_ shared among all the boots).

**Program solution — limited (unverified portions below).** Use `journalctl -b 0/-1/-2 -o cat` for message-only logs. Normalize volatile PIDs and addresses only when they are not the thing being investigated. Deduplicate within each boot before concatenating; otherwise repeated messages within one boot would falsely appear shared.

**Limitation (unverified):** Three real boot logs were unavailable; the supplied messages prove the set-comparison method, not findings about the host.

[Runnable script](../solutions/04_data-wrangling/04-05.sh). Inspect it first; the launcher creates a temporary work directory and HOME, then removes them. Variables `$COURSE` and `$PY` name the local course and Python interpreter.

[run here] From the repository root:

```bash
bash courses/missing_semester/solutions/run.sh 04-05
```

Executed body:

```bash
printf 'service ready
only zero
service ready
' >boot0
printf 'service ready
only one
' >boot1
printf 'service ready
only two
' >boot2
for f in boot0 boot1 boot2; do sort -u "$f"; done | sort | uniq -c | awk '$1 != 3'
```

[run here] Captured stdout (exit 0):

```text
      1 only one
      1 only two
      1 only zero
```

## Exercise 6

> 6. Find an online data set like [this
>    one](https://commons.wikimedia.org/wiki/Data:Wikipedia_statistics/data.tab), [this
>    one](https://ucr.fbi.gov/crime-in-the-u.s/2016/crime-in-the-u.s.-2016/topic-pages/tables/table-1),
>    or maybe one [from
>    here](https://www.springboard.com/blog/data-science/free-public-data-sets-data-science-project/).
>    Fetch it using `curl` and extract out just two columns of numerical
>    data. If you're fetching HTML data,
>    [`pup`](https://github.com/EricChiang/pup) might be helpful. For JSON
>    data, try [`jq`](https://stedolan.github.io/jq/). Find the min and
>    max of one column in a single command, and the difference of the sum
>    of each column in another.

**Program solution — solved.** The fetched public course Git history supplies two numerical columns: author and committer Unix timestamps. They measure recorded times, not work duration. The offline curl transfer reads the bundled dataset; min/max operate on column one, and the second command subtracts column sums. Source acquisition is recorded in provenance.

[Runnable script](../solutions/04_data-wrangling/04-06.sh). Inspect it first; the launcher creates a temporary work directory and HOME, then removes them. Variables `$COURSE` and `$PY` name the local course and Python interpreter.

[run here] From the repository root:

```bash
bash courses/missing_semester/solutions/run.sh 04-06
```

Executed body:

```bash
curl --fail --silent "file://$COURSE/assets/commit-times.tsv" >data.tsv
awk 'NR==1{min=max=$1} {if($1<min)min=$1;if($1>max)max=$1} END{printf "min=%.0f max=%.0f\n",min,max}' data.tsv
awk '{a+=$1;b+=$2} END{printf "sum difference=%.0f\n",a-b}' data.tsv
```

[run here] Captured stdout (exit 0):

```text
min=1777140102 max=1790606330
sum difference=-399520
```

