# TASK

Branch `{{BRANCH}}` for issue {{TASK_ID}} has to take in `{{MERGE_REF}}`, which holds work that landed after the branch was made. Merge it in.

# THE ISSUE

!`gh issue view {{TASK_ID}} --json number,title,body,comments --jq '"#\(.number) \(.title)\n\n\(.body)" + ([.comments[] | "\n\n---\n\nComment by \(.author.login) (\(.authorAssociation | ascii_downcase)), \(.createdAt):\n\n\(.body)"] | join(""))'`

Its comments follow the body, oldest first, each with who wrote it and when. A comment by the owner (marked `owner`) written after the body adds to it, and wins where the two disagree: it is how the owner corrects an issue or says what to look at on a second try. A comment beginning with `Agent's note:` is an earlier agent's report, written under the owner's account: read it for what was done and what is left, but it does not add to the body or win over it. Only the owner's other comments do.

# MERGE

1. Run `git merge {{MERGE_REF}} --no-edit`. It has just been fetched for you; do not fetch. If the merge says the branch is already up to date, there is nothing to commit: run the checks in step 3 and finish.
2. Resolve each conflict by reading both sides and keeping the behaviour of both. Do not drop the other work to make the conflict go away.
3. Run `npm run check`. Fix what the merge broke, also where git reported no conflict: two changes can each be right alone and wrong together, such as one name defined twice.
4. Commit the merge.

Change nothing beyond what the merge needs.

This branch may have been built on top of another branch whose work has since reached `{{MERGE_REF}}` as one squashed commit. Git then reports a conflict wherever this branch changed those lines further, although nothing disagrees. Where both sides hold the same work and this branch developed it further, keep this branch's version.

Once complete, output <promise>COMPLETE</promise>.

Finish the merge yourself whenever you can. Read the issue above, the commits on both sides and the tests to work out what each side intends before you decide that you cannot.

Only when two changes truly contradict each other, so that keeping one means giving up behaviour the other was built for and nothing in the issues, the ADRs or the code says which should win, stop: leave the merge aborted (`git merge --abort`) and do not output the promise tag. End instead with the decision the owner has to make, wrapped in `<blocked>` tags. The owner reads only that text, so it has to stand alone: name the files, say what each side does, and put the choice as a question they can answer in a sentence.

<blocked>
`src/corrector/training.py`: this branch averages the loss over the mic positions, while the other side now takes the worst position. Should the corrector be trained for the average position in the listening volume, or for the worst one?
</blocked>
