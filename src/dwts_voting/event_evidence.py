"""Episode evidence used to refine the competition CSV's weekly windows."""

PROBLEM_URL = (
    "https://www.contest.comap.com/undergraduate/contests/mcm/contests/2026/"
    "problems/2026_MCM_Problem_C.pdf"
)
S18_URL = (
    "https://abcnews.com/blogs/entertainment/2014/03/"
    "dancing-with-the-stars-sean-avery-diana-nyad-exit-in-1st-season-18-"
    "elimination"
)
S33_FIRST_CUT_URL = (
    "https://www.pennlive.com/tv/2024/09/"
    "how-to-watch-dancing-with-the-stars-tonight-92424-free-live-stream-"
    "time-channel.html"
)
S33_FINALE_URL = (
    "https://www.dgepress.com/storage/uploads/95/27/"
    "9527E88E-30EF-3A31-94A7-B5FC7AE0BDA8/press-release-11-1379809.pdf"
)
S32_FINALE_URL = (
    "https://abc7.com/amp/post/"
    "dancing-with-the-stars-semifinals-dwts-2023-xochitl-gomez/14115538/"
)
S32_VOTE_URL = (
    "https://hollywoodlife.com/2023/11/28/"
    "dancing-with-the-stars-season-32-semi-finals-recap-who-went-home/"
)
S32_SAVE_URL = (
    "https://www.tvline.com/news/"
    "dancing-with-the-stars-judges-save-eliminated-rule-change-explained-"
    "1235168027/"
)
S34_RULE_URL = (
    "https://ew.com/"
    "dwts-producer-reveals-how-scores-and-votes-are-calculated-11857082"
)

# (Automatically eliminated, eliminated by judges, saved by judges, source).
MIXED_EVENTS = {
    (29, 10): (
        "Johnny Weir",
        "Skai Jackson",
        "Justina Machado",
        "https://www.tvline.com/recaps/"
        "dancing-with-the-stars-recap-season-29-finalists-revealed-"
        "1234595232/",
    ),
    (30, 4): (
        "Brian Austin Green",
        "Matt James",
        "Kenya Moore",
        "https://abcnews.com/GMA/Culture/"
        "dancing-stars-season-30-recap-home-shocking-double/"
        "story?id=80555129",
    ),
    (30, 8): (
        "Olivia Jade",
        "Jimmie Allen",
        "Melora Hardin",
        "https://www.goodmorningamerica.com/amp/culture/story/"
        "dancing-stars-season-30-recap-olivia-jade-jimmie-81054077",
    ),
    (30, 9): (
        "Melora Hardin",
        "Suni Lee",
        "Amanda Kloots",
        "https://www.tvinsider.com/1022202/"
        "dwts-season-30-semi-finals-finale-judges-save/",
    ),
    (31, 8): (
        "Heidi D'Amelio",
        "Vinny Guadagnino",
        "Trevor Donovan",
        "https://www.tvinsider.com/1068780/"
        "dancing-with-the-stars-season-31-episode-9-recap-vinny-guadagnino-"
        "heidi-damelio-eliminated/",
    ),
    (31, 9): (
        "Trevor Donovan",
        "Daniel Durant",
        "Shangela",
        "https://www.tvinsider.com/1069914/"
        "dancing-with-the-stars-semifinals-season-31-trevor-donovan-daniel-"
        "durant-eliminated/",
    ),
}
S30_DISNEY_SCORES = (
    "https://abc7news.com/post/"
    "dancing-with-the-stars-brian-austin-green-matt-james-elimination/"
    "11119664/"
)
STAGED_SOURCES = {
    (17, 11): (
        "https://abcnews.com/blogs/entertainment/2013/11/"
        "dancing-with-the-stars-bill-engvall-booted-on-first-night-of-finals"
    ),
    (23, 11): (
        "https://abcnews.com/amp/Entertainment/"
        "jana-kramer-voted-off-dancing-stars-james-laurie/"
        "story?id=43707713"
    ),
}
CARRYOVER_WINDOWS = {
    (33, 2): (
        (1, 2),
        S33_FIRST_CUT_URL,
        "two-week scoring and voting pooled, then double elimination",
    ),
    (32, 11): (
        (10, 11),
        f"{S32_FINALE_URL} | {S32_VOTE_URL}",
        "all five semi-finalists advanced; scores and votes carried over",
    ),
    (33, 9): (
        (8, 9),
        S33_FINALE_URL,
        "all five semi-finalists advanced; scores and votes carried over",
    ),
}

# Scoring and voting windows can differ, even within a first elimination.
S28_FIRST_URL = (
    "https://www.wnypapers.com/news/article/current/2019/09/24/138561/"
    "dancing-with-the-stars-has-first-elimination-announces-movie-night"
)
S29_FIRST_URL = (
    "https://www.bbcstudiospressroom.com/press/"
    "the-15-celebrity-and-pro-dancer-couples-compete-another-week-on-abcs-"
    "dancing-with-the-stars-for-the-coveted-mirrorball-trophy-tuesday-"
    "sept-22/"
)
S30_FIRST_URL = (
    "https://www.etonline.com/"
    "dancing-with-the-stars-see-which-couple-goes-home-in-1st-elimination-"
    "of-season-30-172920"
)
S30_FIRST_VOTES_URL = (
    "https://www.justjared.com/2021/09/27/"
    "who-went-home-on-dancing-with-the-stars-first-elimination-spoilers-"
    "revealed/"
)

SCORE_ONLY_CARRYOVER_WINDOWS = {
    (28, 2): (
        (1, 2),
        (2,),
        S28_FIRST_URL,
        "no audience vote in week 1; first vote in week 2 with scores "
        "pooled over two weeks",
    ),
    (29, 2): (
        (1, 2),
        (2,),
        S29_FIRST_URL,
        "BBC Studios release confirms two weeks of scores and the first "
        "live vote in week 2",
    ),
}
CARRYOVER_WINDOWS.update({
    (28, 4): (
        (3, 4),
        "https://talentrecap.com/"
        "why-dwts-weeks-without-eliminations-are-not-a-waste/",
        "Ray Lewis withdrew and cancelled the vote elimination; two weeks "
        "of scores and votes carried over",
    ),
    (28, 6): (
        (5, 6),
        "https://www.etonline.com/"
        "dancing-with-the-stars-season-28-week-6-2019-10-21-live-updates",
        "Disney week had no elimination; two weeks of scores and live "
        "votes pooled",
    ),
    (30, 2): (
        (1, 2),
        f"{S30_FIRST_URL} | {S30_FIRST_VOTES_URL}",
        "first two weeks of scores and votes pooled before the first "
        "elimination",
    ),
    (34, 2): (
        (1, 2),
        "https://swimsuit.si.com/swimnews/"
        "dancing-with-the-stars-season-34-episode-2-live-recap | "
        "https://www.justjared.com/2025/09/23/"
        "dancing-with-the-stars-2025-spoilers-who-went-home-on-night-2-"
        "see-here/",
        "first two weeks of scores and audience votes pooled for a double "
        "elimination",
    ),
    (34, 6): (
        (5, 6),
        "https://abc7.com/post/"
        "dancing-stars-week-6-popular-couple-sent-home-wicked-night-"
        "celebrating-music-movies/18054547/",
        "Dedication Night had no elimination; two weeks of scores and "
        "votes carried over",
    ),
})
# The same generic two-stage likelihood applies in the earlier percentage era
# when the bottom three, automatic exit and subsequent judges' decision are
# known.
MIXED_EVENTS.update({
    (9, 6): (
        "Melissa Joan Hart",
        "Louie Vito",
        "Michael Irvin",
        "https://abcnews.com/GMA/FallConcert/"
        "melissa-joan-hart-louie-vito-off-dancing-stars/story?id=8930600",
    ),
    (9, 7): (
        "Michael Irvin",
        "Mark Dacascos",
        "Aaron Carter",
        "https://www.cbsnews.com/news/irvin-dacascos-booted-from-dancing/ | "
        "https://mkcspeaks.wordpress.com/2009/11/03/"
        "dwts-season-9-week-7-results/",
    ),
})

# Episodes that cannot be represented as ordinary contemporaneous weekly
# observations without an additional model of their timing or restrictions.
# (Recorded historical score window, recorded voting weeks, source, reason).
EXCLUDED_SPECIAL_EVENTS = {
    (7, 1): (
        "split-night",
        (),
        "https://www.cbsnews.com/news/ross-steps-quickly-to-dancing-exit/",
        "Jeffrey Ross and Ted McGinley exited on separate nights; scores "
        "and slots need segment alignment",
    ),
    (8, 2): (
        "first two weeks plus dance-off",
        (1, 2),
        "https://www.gettyimages.com.au/detail/news-photo/"
        "episode-802a-in-a-thrilling-new-twist-the-bottom-two-news-photo/"
        "93733708",
        "bottom two recounted using dance-off scores and original votes; "
        "CSV does not separate the two scoring sets",
    ),
    (8, 3): (
        "extra dance-off",
        (),
        "https://thetvdb.com/series/dancing-with-the-stars/allseasons/"
        "official",
        "early dance-off rules also need per-episode score and voting "
        "window separation",
    ),
    (9, 1): (
        "grouped by gender",
        (),
        "https://abcnews.com/GMA/FallConcert/"
        "ashley-hamilton-macy-gray-dancing/story?id=8652821",
        "men and women competed on separate nights with one exit per group",
    ),
    (14, 5): (
        "regular scores plus dance-off",
        (5,),
        "https://abcnews.com/blogs/entertainment/2012/04/"
        "dancing-with-the-stars-season-14-gavin-degraw-voted-off-in-week-5",
        "the danger pair faced an extra dance-off and judges chose the "
        "exit; regular percentage constraints do not apply",
    ),
    (14, 6): (
        "regular scores plus dance-off",
        (6,),
        "https://abcnews.com/blogs/entertainment/2012/04/"
        "dancing-with-the-stars-season-14-gladys-knight-eliminated-in-week-6-"
        "split-decision",
        "extra dance-off for the danger pair",
    ),
    (14, 7): (
        "regular scores plus dance-off",
        (7,),
        "https://abcnews.com/blogs/entertainment/2012/05/"
        "dancing-with-the-stars-season-14-jaleel-white-voted-off-in-week-7-"
        "of-season-14/",
        "extra dance-off for the danger pair",
    ),
    (17, 2): (
        "historic window order unresolved",
        (),
        "https://abcnews.com/blogs/entertainment/2013/09/"
        "dancing-with-the-stars-keyshawn-is-first-booted-star-of-season-17/ "
        "| https://www.aceshowbiz.com/news/view/00064400.html",
        "first-round voting and live scoring were scheduled independently",
    ),
    (17, 7): (
        "phone-voting failure carryover",
        (),
        "https://www.cbsnews.com/news/"
        "dancing-with-the-stars-a-voting-snafu-and-a-perfect-score/ | "
        "https://abcnews.com/blogs/entertainment/2013/10/"
        "dancing-with-the-stars-nicole-snooki-polizzi-booted-from-ballroom-"
        "floor/",
        "old votes were voided and scores carried over; window needs "
        "rebuilding",
    ),
    (18, 5): (
        "3+4",
        (3, 4),
        "https://abcnews.com/blogs/entertainment/2014/04/"
        "dancing-with-the-stars-partners-switch-davis-outshines-competition",
        "week-3 withdrawal and week-4 partner switch caused carryover; "
        "week-5 exit announced after reverse alignment",
    ),
    (19, 6): (
        "4+5",
        (4, 5),
        "https://www.cbsnews.com/news/"
        "dancing-with-the-stars-recap-jessie-j-and-the-switch-up-challenge/",
        "switch-up week scores and votes combined with the previous week; "
        "exit announced the next week",
    ),
    (20, 2): (
        "1",
        (1,),
        "https://abcnews.com/amp/Entertainment/"
        "dancing-stars-2015-redfoo-week-season-20/story?id=29853500",
        "week-1 votes determined Redfoo's exit in week 2",
    ),
    (21, 2): (
        "split-night",
        (),
        "https://abcnews.com/amp/Entertainment/"
        "dancing-stars-2015-jockey-victor-espinoza-running/"
        "story?id=33962145 | "
        "https://www.realitytvworld.com/news/"
        "dancing-with-stars-eliminates-victor-espinoza-and-karina-smirnoff-"
        "18564a.php",
        "Chaka exited Monday and Victor Tuesday; scores and votes need "
        "segment alignment",
    ),
    (22, 2): (
        "1",
        (1,),
        "https://realitytvworld.com/news/"
        "dancing-with-stars-recap-geraldo-rivera-and-pro-partner-edyta-"
        "sliwinska-eliminated-19526.php",
        "week-1 scores and votes determined Geraldo's exit in week 2",
    ),
    (22, 6): (
        "4+5",
        (4, 5),
        "https://abcnews.com/Entertainment/"
        "dancing-stars-doug-flutie-eliminated-wanya-morris-earns/"
        "story?id=38667486 | "
        "https://www.mjsbigblog.com/"
        "dwts-season-22-week-6-songs-dances-spoilers.htm",
        "Disney and partner-switch weeks' scores and votes determined the "
        "next week's exit",
    ),
    (22, 7): (
        "6",
        (6,),
        "https://abcnews.com/Entertainment/"
        "dancing-stars-2016-kim-fields-von-miller-voted/"
        "story?id=38827099",
        "previous week's scores and votes determined this double exit",
    ),
    (22, 9): (
        "8",
        (8,),
        "https://abcnews.com/Entertainment/"
        "dwts-2016-wanya-morris-antonio-brown-booted-season/"
        "story?id=39156505",
        "semi-final announced a double exit decided by the previous week's "
        "votes and scores",
    ),
    (23, 3): (
        "dance-off immunity",
        (),
        "https://abcnews.com/Entertainment/"
        "dwts-season-23-texas-gov-rick-perry-booted/story?id=42402721",
        "this week's winner earned immunity; full CSV scoring lineup "
        "differs from the actual elimination candidate set",
    ),
    (25, 2): (
        "split-night",
        (),
        "https://abcnews.com/amp/Entertainment/"
        "dancing-stars-expect-2nd-week/story?id=50088557 | "
        "https://www.assignmentx.com/2017/tv-review-dancing-with-the-stars-"
        "season-25-week-2-barbara-corcoran-eliminated/",
        "two nights within one CSV week held separate exits; windows need "
        "segment alignment",
    ),
    (25, 7): (
        "6",
        (6,),
        "https://www.wwe.com/section/overtheropes/article/"
        "nikki-bella-eliminated-on-dancing-with-the-stars",
        "double exit was decided by the previous week's scores and votes",
    ),
}

# Verified multi-exit disclosures. For older single-performance/results shows,
# the identified roster and scores use the contest's week-labelled convention
# unless the source documents a different voting window.
DIRECT_MULTI_EVIDENCE = {
    (8, 4): (
        "https://www.washingtonexaminer.com/news/786241/"
        "apple-co-founder-playboy-model-booted-from-the-dancing-with-the-"
        "stars/ | https://www.realityblurred.com/realitytv/2009/04/"
        "dancing-with-the-stars-8-woz_holly_out/"
    ),
    (14, 8): (
        "https://abcnews.com/blogs/entertainment/2012/05/"
        "dancing-with-the-stars-melissa-gilbert-and-roshon-fegan-voted-off-"
        "in-week-8-of-season-14"
    ),
    (15, 3): (
        "https://abcnews.com/blogs/entertainment/2012/10/"
        "castroneves-lachey-voted-off-in-week-3-of-dancing-with-the-stars-"
        "all-stars"
    ),
    (15, 9): (
        "https://abcnews.com/blogs/entertainment/2012/11/"
        "apolo-ohno-emmitt-smith-voted-off-in-dancing-with-the-stars-all-"
        "stars-semifinals"
    ),
    (20, 8): (
        "https://abcnews.com/Entertainment/"
        "dancing-stars-2015-bachelor-chris-soules-shark-tanks/"
        "story?id=30829098"
    ),
    (26, 1): (
        "https://www.buddytv.com/"
        "dancing-with-the-stars-athletes-spoilers-first-dances-revealed-for-"
        "night-1-eliminations/"
    ),
    (33, 3): (
        "https://abc30.com/amp/post/"
        "dancing-stars-takes-hair-metal-night-heres-went-home-during-double-"
        "elimination/15406679/"
    ),
}

# Score totals are known to reflect two performances, while the voting window
# still needs explicit confirmation. These events remain descriptive until
# their windows are verified; no historical voting window is claimed.
PENDING_WINDOW_EVIDENCE = {
    (4, 2): (
        "1+2",
        "https://www.cbsnews.com/news/porizkova-hangs-up-her-dancing-shoes/",
    ),
    (10, 2): (
        "1+2",
        "https://www.cbsnews.com/news/shannen-doherty-first-to-go-on-dancing/",
    ),
    (12, 2): (
        "1+2",
        "https://radaronline.com/exclusives/2011/03/video-ralph-macchio-leads-"
        "after-week-2-dancing-with-stars-first-elimination/",
    ),
    (14, 2): (
        "1+2",
        "https://abcnews.com/blogs/entertainment/2012/03/"
        "martina-navratilova-first-celeb-eliminated-from-dancing-with-the-"
        "stars-season-14/",
    ),
}

# The problem explicitly explains the timing of Trista's exit as week 2.
OFFICIAL_WEEK_EXCEPTIONS = {(1, 2)}
TEMPORARY_PARTNER_WEEKS = {
    (18, 4): (
        "https://abcnews.com/blogs/entertainment/2014/04/"
        "dancing-with-the-stars-partners-switch-davis-outshines-competition"
    ),
    (19, 5): (
        "https://www.cbsnews.com/news/"
        "dancing-with-the-stars-recap-jessie-j-and-the-switch-up-challenge/"
    ),
    (22, 5): (
        "https://www.mjsbigblog.com/"
        "dwts-season-22-week-6-songs-dances-spoilers.htm"
    ),
}
