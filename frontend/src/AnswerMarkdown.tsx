import ReactMarkdown from 'react-markdown';

// 功能：安全显示答案的段落、分组和列表；来源链接仍由可信引用卡片提供。
export function AnswerMarkdown({ text }: { text: string }) {
  return <div className="answer-markdown">
    <ReactMarkdown
      skipHtml
      unwrapDisallowed
      allowedElements={['p', 'strong', 'em', 'ul', 'ol', 'li', 'h3', 'h4', 'blockquote', 'br']}
    >{text}</ReactMarkdown>
  </div>;
}
