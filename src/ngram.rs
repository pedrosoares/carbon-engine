// Copyright 2026 Carbonis Fundatus
// SPDX-License-Identifier: Apache-2.0

//! N-gram (prompt lookup) drafts for speculative decoding (`--ngram-spec`).
//!
//! A request's next tokens often repeat earlier text: code being edited, a quoted document, a
//! list being continued. The drafter finds the latest earlier place where the request's last
//! few tokens occurred and proposes the tokens that followed there; the verify step keeps the
//! prefix the model itself would have produced (see `Scheduler::spec_decode_step`), so drafts
//! never change the output, only how many tokens a step yields.

/// Drafts for the continuation of `tokens` (prompt and output so far, its last token not yet
/// fed): the up to `drafts` tokens after the most recent earlier occurrence of its longest
/// suffix of `min_match..=max_match` tokens. Empty when no suffix of `min_match` tokens recurs.
pub fn draft(tokens: &[u32], min_match: usize, max_match: usize, drafts: usize) -> Vec<u32> {
    let n = tokens.len();
    let min_match = min_match.max(1);
    if drafts == 0 || n < min_match + 1 {
        return vec![];
    }
    let max_match = max_match.max(min_match).min(n - 1);
    let last = tokens[n - 1];
    // (match length, index after the matched occurrence); scanning back from the end, so among
    // equally long matches the most recent wins
    let mut best = (0usize, 0usize);
    for i in (0..n - 1).rev() {
        if tokens[i] != last {
            continue;
        }
        let mut m = 1;
        while m < max_match && m <= i && tokens[i - m] == tokens[n - 1 - m] {
            m += 1;
        }
        if m > best.0 {
            best = (m, i + 1);
            if m == max_match {
                break;
            }
        }
    }
    if best.0 < min_match {
        return vec![];
    }
    tokens[best.1..(best.1 + drafts).min(n)].to_vec()
}

#[cfg(test)]
mod tests {
    use super::draft;

    #[test]
    fn continues_the_latest_longest_match() {
        // "1 2 3 4 5 ... 9 2 3 4 6 7 ... 1 2 3": the suffix "2 3" occurs twice, "1 2 3" once
        let t = [1, 2, 3, 4, 5, 9, 2, 3, 4, 6, 7, 1, 2, 3];
        assert_eq!(draft(&t, 2, 4, 3), vec![4, 5, 9]);
        // with matches of at most 2 tokens the most recent "2 3" wins
        assert_eq!(draft(&t, 2, 2, 3), vec![4, 6, 7]);
    }

    #[test]
    fn no_match_no_draft() {
        assert!(draft(&[1, 2, 3, 4], 2, 4, 4).is_empty());
        // a single recurring token is below the minimum match
        assert!(draft(&[5, 1, 2, 5], 2, 4, 4).is_empty());
        assert_eq!(draft(&[5, 1, 2, 5], 1, 4, 2), vec![1, 2]);
        assert!(draft(&[], 2, 4, 4).is_empty());
        assert!(draft(&[1, 2, 1, 2], 2, 4, 0).is_empty());
    }

    #[test]
    fn drafts_stop_at_the_end_of_the_tokens() {
        // the match ends right before the suffix: only what follows it exists
        let t = [7, 8, 9, 7, 8];
        assert_eq!(draft(&t, 2, 4, 5), vec![9, 7, 8]);
        // a repeated token: "3 3 3" matched one back proposes the one token after it
        assert_eq!(draft(&[3, 3, 3, 3], 2, 3, 4), vec![3]);
    }
}
