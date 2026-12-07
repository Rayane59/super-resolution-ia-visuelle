local sections = 0

function Header(heading)
  if heading.level ~= 1 then
    return nil
  end
  sections = sections + 1
  if sections == 1 or sections == 3 then
    return nil
  end
  return { pandoc.RawBlock("typst", "#pagebreak(weak: true)"), heading }
end
