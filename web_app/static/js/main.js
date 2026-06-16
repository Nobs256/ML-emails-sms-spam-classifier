document.addEventListener('DOMContentLoaded', function() {
    // Handle Search Bar
    const searchInput = document.querySelector('.search-bar input');
    if (searchInput) {
        searchInput.addEventListener('keypress', function(e) {
            if (e.key === 'Enter') {
                const query = e.target.value;
                window.location.href = `/?q=${encodeURIComponent(query)}`;
            }
        });
    }

    // Handle Select All Checkbox
    const selectAll = document.getElementById('selectAll');
    if (selectAll) {
        selectAll.addEventListener('change', function() {
            const checkboxes = document.querySelectorAll('.email-row .form-check-input');
            checkboxes.forEach(cb => cb.checked = selectAll.checked);
        });
    }
});