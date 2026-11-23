// Trích chữ của một file PDF bằng PDFKit (macOS). Dùng: osascript -l JavaScript pdf_text.js <file.pdf>
// Mỗi trang được nối bằng dòng "\f" để script khác biết ranh giới trang.
ObjC.import('PDFKit');
function run(argv) {
  var doc = $.PDFDocument.alloc.initWithURL($.NSURL.fileURLWithPath(argv[0]));
  if (!doc) { throw new Error('cannot open ' + argv[0]); }
  var pages = [];
  for (var i = 0; i < doc.pageCount; i++) {
    var s = doc.pageAtIndex(i).string;
    pages.push(s ? s.js : '');
  }
  return pages.join('\n\f\n');
}
