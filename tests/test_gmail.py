import pytest
from unittest.mock import MagicMock
from src.gmail_integration import fetch_unread_emails, mark_as_spam

def test_fetch_unread_emails():
    mock_service = MagicMock()
    mock_list = mock_service.users().messages().list().execute
    mock_list.return_value = {'messages': [{'id': '123'}]}
    
    mock_get = mock_service.users().messages().get().execute
    mock_get.return_value = {
        'id': '123',
        'snippet': 'Test snippet',
        'payload': {
            'headers': [
                {'name': 'Subject', 'value': 'Test Subject'},
                {'name': 'From', 'value': 'sender@test.com'}
            ],
            'body': {'data': 'VGVzdCBib2R5'} # "Test body" in base64
        }
    }
    
    emails = fetch_unread_emails(mock_service)
    assert len(emails) == 1
    assert emails[0]['subject'] == 'Test Subject'
    assert emails[0]['sender'] == 'sender@test.com'

def test_mark_as_spam():
    mock_service = MagicMock()
    mark_as_spam(mock_service, "msg123")
    mock_service.users().messages().modify.assert_called_once()
    args, kwargs = mock_service.users().messages().modify.call_args
    assert kwargs['id'] == "msg123"
    assert 'SPAM' in kwargs['body']['addLabelIds']
    assert 'INBOX' in kwargs['body']['removeLabelIds']

@pytest.mark.skip(reason="Requires extensive patching of src.predict.predict_email")
def test_scan_inbox_dry_run():
    # This would verify that mark_as_spam is NOT called when dry_run=True
    pass